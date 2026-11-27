#include <bits/stdc++.h>
#include <iostream>
#include <string>
#include <cassert>
#include "eigenmatrix.h"
#include "bsxfun.h"
#include "rootfinder.h"
#include "fmm1d_local_shift_2.h"
#include <lapacke.h>
#include <lapack.h>
#include <cblas.h>

#include "gpu_blas.hpp"

#ifndef ROOTFINDER_STATS
#define ROOTFINDER_STATS 1
#endif

#ifndef MIXED_MODE
#define MIXED_MODE 1   
#endif
#define FP64_TAIL_ITERS 2

#define FP32_TOL_SCALE 32.0   
#ifndef FP32_MIN_SIZE
#define FP32_MIN_SIZE 2048
#endif

using namespace std;

namespace {
std::atomic<long long> rootfinder_calls{0};
std::atomic<long long> rootfinder_iterations{0};
std::atomic<long long> fp32_evaluations{0};
std::atomic<long long> fp64_evaluations{0};
std::atomic<long long> rootfinder_time_ns{0};
std::atomic<long long> initial_eval_time_ns{0};
std::atomic<long long> iteration_eval_time_ns{0};
std::atomic<long long> iteration_update_time_ns{0};

std::atomic<long long> fp32_eval_ns{0};
std::atomic<long long> fp64_eval_ns{0};
std::atomic<long long> fp32_roots{0};   // sum of kRows over FP32 iterations
std::atomic<long long> fp64_roots{0};   // sum of kRows over FP64 iterations

void report_rootfinder_stats() __attribute__((destructor));

void report_rootfinder_stats()
{
    const char* e = getenv("ROOTFINDER_STATS");
    if (e != nullptr && std::string(e) == "1") {
        long long r32 = fp32_roots.load(), r64 = fp64_roots.load();
        fprintf(stderr,
                "RootfinderStats calls=%lld iterations=%lld fp32_evals=%lld fp64_evals=%lld "
                "rootfinder_ms=%.3f initial_eval_ms=%.3f iteration_eval_ms=%.3f "
                "iteration_update_ms=%.3f "
                "fp32_ns_per_elem=%.3f fp64_ns_per_elem=%.3f\n",
                rootfinder_calls.load(), rootfinder_iterations.load(),
                fp32_evaluations.load(), fp64_evaluations.load(),
                rootfinder_time_ns.load() / 1.0e6,
                initial_eval_time_ns.load() / 1.0e6,
                iteration_eval_time_ns.load() / 1.0e6,
                iteration_update_time_ns.load() / 1.0e6,
                r32 ? (double)fp32_eval_ns.load() / r32 : 0.0,
                r64 ? (double)fp64_eval_ns.load() / r64 : 0.0);
    }
}
struct RootfinderStatsGuard {
    RootfinderStatsGuard()
    {
        rootfinder_calls.fetch_add(1);
    }
};
}

double dot(vector<double>& a, vector<double>& b, int n)
{
    double result = 0;
    for(unsigned int i = 0; i <= (unsigned)n; ++i)
        result +=a[i]*b[i];

    return result;
}


double PSI_1(vector<double>& v, double x, int iter, vector<double>&delta)
{
    vector<double>temp_v;
    vector<double>temp_delta;
    for(unsigned int i = 0; i <=(unsigned)iter; i++)
    {
        temp_v.push_back((v[i]*v[i]));
        double temp = delta[i] - x;
        temp_delta.push_back(1/temp);
    }
    return dot(temp_v,temp_delta, iter);
}


double DPSI_1(vector<double>& v, double x, int iter, vector<double>& delta)
{
    vector<double>temp_v;
    vector<double>temp_delta;
    for(unsigned int i = 0; i <=(unsigned)iter; i++)
    {
        temp_v.push_back((v[i]*v[i]));

        double temp = delta[i] - x;
        temp = temp*temp;
        temp_delta.push_back(1/temp);
    }
    return dot(temp_v,temp_delta, iter);
}


double PSI_2(vector<double>&v, double x, vector<double>&delta)
{
    vector<double>temp_v;
    vector<double>temp_d;
    for(unsigned int i = 0; i <(unsigned)v.size()-1; i++)
    {
        temp_v.push_back(v[i]*v[i]);

        double temp = delta[i]-x;
        temp_d.push_back(1/temp);
    }
    return dot(temp_v, temp_d, temp_v.size()-1);
}


double DPSI_2(vector<double>&v, double x, vector<double>&delta)
{
    vector<double>temp_v;
    vector<double>temp_d;
    for(unsigned int i = 0; i <(unsigned)v.size()-1; i++)
    {
        temp_v.push_back(v[i]*v[i]);

        double temp = delta[i]-x;
        temp = temp*temp;
        temp_d.push_back(1/temp);
    }
    return dot(temp_v, temp_d, temp_v.size()-1);
}


double PHI_2(vector<double>&v, double x, vector<double>& delta)
{
    double temp = v[v.size()-1];
    temp = temp *temp;
    temp = temp / (delta[delta.size()-1] - x);

    return temp;
}


double DPHI_2(vector<double>&v, double x, vector<double>& delta)
{
    double temp = v[v.size()-1];
    temp = temp *temp;
    double temp2 =  (delta[delta.size()-1] - x);
    temp2 = temp2 * temp2;

    return temp/temp2;
}


double PHI_1(vector<double>& v, double x, int iter, int n, vector<double>& delta)
{
    
    vector<double> temp_v;
    vector<double> temp_delta;

    for(unsigned int i =n-1; i >(unsigned)iter; --i)
    {        
        temp_v.push_back((v[i]*v[i]));
        
        double temp = delta[i] - x;
        temp_delta.push_back(1/temp);        
    }

    return dot(temp_v,temp_delta, temp_v.size()-1);
}


double DPHI_1(vector<double>& v, double x, int iter, int n, vector<double>& delta)
{

    vector<double> temp_v;
    vector<double> temp_delta;

    for(unsigned int i =n-1; i >(unsigned)iter; --i)
    {        
        temp_v.push_back((v[i]*v[i]));
        
        double temp = delta[i] - x;
        temp = temp*temp;
        temp_delta.push_back(1/temp);        
    }

    return dot(temp_v,temp_delta, temp_v.size()-1);

}
 
/*
// This for testing the output of matrix
void printArray(double **Arr, int row, int col, const char* filename="debugoutput.txt")
{
#if 0
    ofstream txtOut;
    txtOut.open(filename, std::ofstream::out | std::ofstream::app);
    double *A = *Arr;
    for(unsigned int i = 0; i <(unsigned)row; i++)
    {
        for(int j=0; j < col; j++)
        {
            txtOut<<setprecision(12)<<A[j+i*col]<<"\n";
        }
    }
    txtOut.close();
#endif
}
*/

Root *rootfinder(vector<double>& d,vector<double>& v, double N)
{
    #if ROOTFINDER_STATS
        RootfinderStatsGuard stats_guard;
        const auto rootfinder_start = std::chrono::steady_clock::now();
    #endif
    /*ofstream txtOut;
    txtOut.open("rootfinder_input.txt", std::ofstream::out | std::ofstream::app);
    txtOut<<d.size()<<"\n";
    txtOut<<v.size()<<"\n";
    txtOut<<N<<"\n";
    for(int i=0;i<d.size();i++)
	txtOut<<setprecision(12)<<d[i]<<"\n";
    for(int i=0;i<v.size();i++)
	txtOut<<setprecision(12)<<v[i]<<"\n";
    txtOut.close();*/

	//static int fmmcallcount=1;
    /*
    %%% Input:
    %%% d, v: as in secular equation
    %%% N: size threshold to use fmm

    %%% Ouput:
    %%% x: roots of secular equation 
    %%% tau: gaps
    %%% org: shifts for each root
    */
    if((d.size() == 0) || (v.size()==0))
        assert(false);

    Root * results;

    int dSize = d.size();
    int n = v.size();
    if(dSize != n)
    {
        cout << "not computable\n";
        assert(false);
    }
    //edge case
    if(n == 1)
    {
	    results = new Root(1);
	    double temp = (v[0]*v[0]) + d[0];
	    results->x=new double(temp);
            results->org = new int(0);
            temp = temp - d[0];
            results->tau.push_back(temp);        
            results->percent = 1;
            return results;
    }

    results = new Root(n-1);
    double C = 64;
    int record = 1;
    double alpha = 0;
    int r = 50;
    long double N0 = 1048576;
    double percent = 1;
    
    double FMM_ITER = ceil(log(n)/log(2))-6 > 5?ceil(log(n)/log(2))-6:5;

    const int TOTAL_ITERATIONS = static_cast<int>(FMM_ITER);
    const int FP32_ITERATIONS = std::max(0, TOTAL_ITERATIONS - FP64_TAIL_ITERS);
    const float EPS_FP32 = std::numeric_limits<float>::epsilon();

    int Flag = 1;
    int MAX_ITER = 100;
    double eps = 2.2204e-16;
    
    int stop_criteria = 1;
    int display_warning =1;
   
    std::vector<double> iter(n, 0);
    std::vector<double> residual(n, 0);
    std::vector<double> erretms(n, 0);
 
    double v_norm = vec_norm(v);
    double rho    = 1 / (v_norm*v_norm);

    results->x=new double[n];
    double* x=results->x;

    int *org = new int[n];
    int org_size = n-1;

    double *v2_arr;   
    v2_arr = new double[n];  

    double *tempD = new double[dSize - 1];  

    std::vector<double>d0(n-1);
    for(int i = 0; i < n-1; ++i)
    {
        v[i] = v[i] / v_norm;
        
        d0[i] = d[i+1] - d[i];
        
        x[i] = (d[i] + d[i+1]) / 2;
	/*if((std::isnan(x[i])))
		printf("FMMCallCount:%d HIT %d: x[i]:%lf d[i]:%lf d[i+1]:%lf dsize:%lu\n",fmmcallcount,i,x[i],d[i],d[i+1], d.size());
        */
        org[i] = i;

        v2_arr[i] = v[i]*v[i];  
    
        tempD[i] = d0[i] / 2;    
    
    }
    v[n-1] = v[n-1] / v_norm;
    v2_arr[n-1] = v[n-1]*v[n-1];    

    int kRows = org_size;
    int kCols  = dSize; 
    double *f0;
    f0 = new double[kRows];
    memset(f0, 0, sizeof(double)*kRows);
    int f0_size = kRows;   
 
    float *v2f = nullptr;
    float *dfl = nullptr;

    float *dorgf = nullptr;

    const float rho_f = static_cast<float>(rho);

    if(n < N && MIXED_MODE != 0)
    {
        v2f = new float[n];
        dfl = new float[n];
        for(int i = 0; i < n; ++i){ v2f[i] = (float)v2_arr[i]; dfl[i] = (float)d[i]; }
        dorgf = new float[kRows];
    }
   
    //printf("fmmcallcount:%d\n",fmmcallcount++);
    if(n >= N)
    {
		/*char fname[64];
		sprintf(fname,"trifmminput_call1_iter0.txt");
		ofstream txtOut;
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		txtOut<<"50\n"; // dummy. to satify matlab load("") command.
		txtOut<<"50\n";// dummy. to satify matlab load("") command.
		txtOut<<r<<"\n";
		txtOut.close();
		printArray(&x,1,org_size,fname);
		double* tempddata=d.data();
		printArray(&tempddata,1,dSize,fname);
		printArray(&(v2_arr),1,org_size+1,fname);
		printArray(&(tempD),1,org_size,fname);
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		for(int i=0;i<org_size;i++)
			txtOut<<org[i]<<"\n";
		txtOut.close();*/

            const bool initial_use_fp32 = (MIXED_MODE != 0) && (n >= FP32_MIN_SIZE);
            double* z;
            if (initial_use_fp32)
                z = trifmm1d_local_shift_fp32(r, x, d.data(), v2_arr, tempD, org, 1, org_size, dSize, 1);
            else
                z = trifmm1d_local_shift(r, x, d.data(), v2_arr, tempD, org, 1, org_size, dSize, 1);

	    assert(kRows == org_size);
        // printf("FMM used: n=%d threshold=%g\n", n, N);
	    //printArray(&z,1,kRows,"trifmmoutput_call1_iter0_zl.txt");
	    double* tempaddr=z+kRows;
	    //printArray(&tempaddr,1,kRows,"trifmmoutput_call1_iter0_zu.txt");
            //f0 = rho - fl - fu;
            for(unsigned int i = 0; i <(unsigned)kRows; ++i)
                f0[i] = rho - z[i] - z[kRows+i];
	    //printArray(&f0,1,kRows,"trifmmoutput_call1_iter0_f.txt");
	    delete [] z;
    }
    else
    {
        // printf("Direct path used: n=%d threshold=%g\n", n, N);
        //  K = d(org) - d.';   
#if MIXED_MODE == 1
        float *K = new float[kRows*kCols];
        float *f0f = new float[kRows];

        for(unsigned int row = 0; row <(unsigned)kRows; ++row){
            for(unsigned int col=0; col <(unsigned)kCols; ++col){
                float temp = dfl[org[row]] - dfl[col] + static_cast<float>(tempD[row]);
                K[col+row*kCols] = 1.0f / temp;
            }
        }
        cblas_sgemv(CblasRowMajor, CblasNoTrans, kRows, kCols, 1.0f, K, kCols, v2f, 1, 0.0f, f0f, 1);
        for(unsigned int i = 0; i <(unsigned)kRows; ++i)
            f0[i] = static_cast<double>(rho_f - f0f[i]);

        delete[] f0f;
        delete[] K;
#else
        double *K = new double[kRows*kCols];

        for(unsigned int row = 0; row <(unsigned)kRows; ++row){
            for(unsigned int col=0; col <(unsigned)kCols; ++col){
                double temp = d[org[row]] - d[col] + tempD[row];
                K[col+row*(kCols)] = 1 / temp;
            }
            f0[row] = 0;
        }
        // f0 = rho - K * v.^2;
        // cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kRows, 1, kCols, 1.0, K, kCols, v2_arr, 1, 0.0, f0, 1);
        cblas_dgemv(CblasRowMajor, CblasNoTrans, kRows, kCols, 1.0, K, kCols, v2_arr, 1, 0.0, f0, 1);
        for(unsigned int i = 0; i <(unsigned)kRows; ++i)
            f0[i] = rho - f0[i];

        delete[] K;
        //K = NULL;
#endif
    }

    #if ROOTFINDER_STATS
    initial_eval_time_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - rootfinder_start).count());
    #endif

    delete [] tempD;

    // h = 2 * diff(v.^2) ./ d0;

    //can be made efficient will do in next round
    std::vector<double>tempvSqr(v2_arr, v2_arr+ n);
    //std::vector<double> h = diff_vec(tempvSqr);
    //std::vector<double> h(n-1);
    std::vector<double>g(f0_size);


    for(int i = 0; i < n-1; ++i)
    {
        double temp = 2*(v2_arr[i+1] - v2_arr[i])/ d0[i];

        g[i] = f0[i] - temp;

        if(f0[i] < 0)
            org[i] = org[i] + 1;
    }
    #if MIXED_MODE == 1
    if(n < N)
    {
        for(int row = 0; row < kRows; ++row)
            dorgf[row] = static_cast<float>(d[org[row]]);
    }
    #endif
    
    double *d1 = d.data();
    double *d2 = d.data() + 1;
    double *v1 = v.data();
    double *v2 = v.data() + 1;
    std::vector<double> xub(n-1,0);
    std::vector<double> xlb(n-1,0);
    std::vector<int> I1;
    I1.reserve(n-1);
    std::vector<int> I2;
    I2.reserve(n-1);   

    for(unsigned int i = 0; i <(unsigned)f0_size; i++)
    {
        if(f0[i]>=0)
            xub[i] = (d2[i] - d1[i]) / 2;
        else
            xlb[i] = (d1[i] - d2[i]) / 2;
    }

    //std::vector<double>xlb0(xlb); //only referenced
    //std::vector<double>xub0(xub);
    double *xlb0 = xlb.data();
    double *xub0 = xub.data();

    // **inital guess**      
    
    std::vector<double>a(n-1); //a = (2*(f0>=0) - 1) .* d0 .* g + v(1:n-1).^2 + v(2:n).^2;
    std::vector<double>b(n -1); //b = ((f0>=0) .* v(1:n-1).^2 - (f0<0) .* v(2:n).^2) .* d0;

    for(unsigned int i = 0; i <(unsigned)n-1; i++)
    {
        double temp_first_part = 0;
        double temp_second_part = 0;
    
        temp_first_part = f0[i]>=0?1:-1;

        temp_first_part *= d0[i]*g[i];
        temp_second_part = tempvSqr[i]+tempvSqr[i+1];
        temp_first_part += temp_second_part;        
        a[i] = temp_first_part;

        temp_first_part = 0;
        temp_second_part = 0; 

        if(f0[i] >= 0)
            temp_first_part = tempvSqr[i];          
        else            
            temp_second_part = tempvSqr[i+1];        

        temp_first_part = (temp_first_part - temp_second_part)*d0[i];     
        b[i] = temp_first_part;

    }    
    

    std::vector<double>tau(org_size, 0);    
    //clearnig previous allocations
    I1.clear(); I2.clear();    

    for(unsigned int i = 0; i <(unsigned)a.size(); i++)
    {

        if(a[i]>0)
            tau[i] = (2*b[i]) / (a[i] + std::sqrt(std::abs( (a[i]*a[i]) - (4*b[i]) * (g[i]))));    
        else
            tau[i] = (a[i] - std::sqrt(std::abs( (a[i]* a[i]) - (4 * b[i]*g[i]) ))) / (2* g[i]);
        
    }

    // **bound check**
    //this vector is same as I in matlab version
    std::vector<int>I_B;
    I_B.reserve(org_size);

    for(unsigned int i = 0; i <(unsigned)tau.size(); i++){
        if((tau[i]<=xlb[i]) | (tau[i]>=xub[i]))
            tau[i] = (xub[i] + xlb[i])/2;      
    
        x[i] = tau[i] + d[org[i]];        //I_B.push_back(i);
    }
   



    
    /*
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%%%%%%  iterate n-1 roots simultaneously  %%%%%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% */
    int iter_ct = 0; //iteration count
    std::vector<double> swtch(n-1, 1);
    std::vector<double> pref;
    std::vector<double> f_prev;
    std::vector<double> J2;
    double *f = new double[org_size];
    double *df = new double[kRows];            

    double  *psi=NULL, *phi=NULL, *dpsi=NULL, *dphi=NULL;
    double *K=NULL, *K1=NULL, *K2=NULL;

    int pd_size = 0;
    if(n < N){
        dpsi = new double[kRows];
        psi = new double[kRows];
        dphi = new double[kRows];        
        phi = new double[kRows];
        K1 = new double[kRows*kCols];
        K2 = new double[kRows*kCols];  
    }

    std::vector<double> res(kRows);
    std::vector<double> c(kRows);
    std::vector<double> c0(kRows);
    std::vector<double> c1(kRows);
    std::vector<double> eta(kRows);

    std::vector<double> tmp;
    tmp.reserve(kRows);

    std::vector<int> Iswtch;
    std::vector<int> Ic;
    std::vector<int> Ia;

    Iswtch.reserve(kRows);
    Ic.reserve(kRows);
    Ia.reserve(kRows);
    while ((iter_ct < FMM_ITER) && Flag)
    {    
        //printf("iteration count %d\n",iter_ct);
        if(iter_ct > 0)
        {
            pref.clear();
            copy(f_prev.begin(), f_prev.end(), back_inserter(pref));            
        }
    
        // **bound check with bisection safeguard**
        //I_B.clear();
        for(unsigned int i = 0; i <(unsigned)tau.size(); i++)
        {
            if((tau[i] == 0) | ((tau[i]*xub[i]) < 0) | ((tau[i]*xlb[i]) < 0) | (std::isnan(tau[i])) | (tau[i] < xlb0[i]) | (tau[i] > xub0[i]))
            {
                tau[i] = (xub[i] + xlb[i]) / 2;
                x[i] = tau[i] + d[org[i]];
            }    
                //I_B.push_back(i);
        }      


        kRows = org_size;
        kCols = dSize;             
       // f = new double[kRows];
       // Select precision for this iteration.
        #if MIXED_MODE == 0
           bool use_fp32 = false;
        #else
            bool use_fp32 = (n >= FP32_MIN_SIZE) && (iter_ct < FP32_ITERATIONS);
        #endif

        // FP32 stopping threshold during FP32 evaluations.
        double eps_it = use_fp32 ? (double)EPS_FP32 * FP32_TOL_SCALE : eps;
        rootfinder_iterations.fetch_add(1);
        if (use_fp32)
            fp32_evaluations.fetch_add(1);
        else
            fp64_evaluations.fetch_add(1);
        const auto iteration_eval_start = std::chrono::steady_clock::now();
        // **secular function evaluation**     
        if(n >= N)
        {
		/*char fname[64];
		sprintf(fname,"trifmminput_call2_iter%d.txt",iter_ct);
		ofstream txtOut;
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		txtOut<<"50\n"; // dummy. to satify matlab load("") command.
		txtOut<<"50\n";// dummy. to satify matlab load("") command.
		txtOut<<r<<"\n";
		txtOut.close();
		printArray(&x,1,org_size,fname);
		double* tempddata=d.data();
		printArray(&tempddata,1,dSize,fname);
		printArray(&(v2_arr),1,org_size+1,fname);
		tempddata=tau.data();
		printArray(&(tempddata),1,org_size,fname);
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		for(int i=0;i<org_size;i++)
			txtOut<<org[i]<<"\n";
		txtOut.close();*/


            //fmm
	    double* z;
            if (use_fp32)
                z = trifmm1d_local_shift_fp32(r, x, d.data(), v2_arr, tau.data(), org, 1, org_size, dSize, 1);
            else
                z = trifmm1d_local_shift(r, x, d.data(), v2_arr, tau.data(), org, 1, org_size, dSize, 1);
		/*sprintf(fname,"trifmmoutput_call2_iter%d_zl.txt",iter_ct);
	    	printArray(&(z),1,kRows,fname);
		sprintf(fname,"trifmmoutput_call2_iter%d_zu.txt",iter_ct);
		double* tempaddr=z+kRows;
	    	printArray(&(tempaddr),1,kRows,fname);*/

	    assert(f != NULL);
	    //Vec.
            for(unsigned int i = 0; i <(unsigned)kRows; ++i)
              f[i] = rho - z[i] - z[kRows+i];
            psi = z; phi = z+kRows; 

	    /*sprintf(fname,"trifmmoutput_call2_iter%d.txt",iter_ct);
	    printArray(&(f),1,kRows,fname);
		sprintf(fname,"trifmminput_call3_iter%d.txt",iter_ct);
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		txtOut<<"50\n";// dummy. to satify matlab load("") command.
		txtOut<<"50\n";// dummy. to satify matlab load("") command.
		txtOut<<r<<"\n";
		txtOut.close();
		printArray(&x,1,org_size,fname);
		tempddata=d.data();
		printArray(&tempddata,1,dSize,fname);
		printArray(&(v2_arr),1,org_size+1,fname);
		tempddata=tau.data();
		printArray(&(tempddata),1,org_size,fname);
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		for(int i=0;i<org_size;i++)
			txtOut<<org[i]<<"\n";
		txtOut.close();*/


            double *zd;
            if (use_fp32)
                zd = trifmm1d_local_shift_fp32(r, x, d.data(), v2_arr, tau.data(), org, 2, org_size, dSize, 1);
            else
                zd = trifmm1d_local_shift(r, x, d.data(), v2_arr, tau.data(), org, 2, org_size, dSize, 1);
            dpsi = zd; dphi = zd+kRows;
            	/*sprintf(fname,"trifmmoutput_call3_iter%d_zl.txt",iter_ct);
	    	printArray(&(zd),1,kRows,fname);
		sprintf(fname,"trifmmoutput_call3_iter%d_zu.txt",iter_ct);
		tempaddr=zd+kRows;
	    	printArray(&(tempaddr),1,kRows,fname);*/

	    //Vec.
            for(unsigned int i = 0; i <(unsigned)kRows; ++i)
              df[i] = zd[i] + zd[kRows+i];

	    //sprintf(fname,"trifmmoutput_call3_iter%d.txt",iter_ct);
	    //printArray(&(df),1,kRows,fname);
	    //assert(0);
	    /*if(fmmcallcount==2) {
		printArray(&(df),1,kRows,"trifmmoutput_f0_call3.txt");
	    	assert(0);
	    }*/
        }

    else
    {    
    if(use_fp32)
        {
        for(int row = 0; row < kRows; ++row) {
            float psi_f = 0.0f, phi_f = 0.0f;
            float dpsi_f = 0.0f, dphi_f = 0.0f;
            const float shift = static_cast<float>(tau[row]);
            for(int col = 0; col < kCols; ++col) {
                const float denominator = dorgf[row] - dfl[col] + shift;
                const float reciprocal = 1.0f / denominator;
                const float weight = v2f[col];
                const float derivative = reciprocal * reciprocal * weight;
                if(col <= row) {
                    psi_f += reciprocal * weight;
                    dpsi_f += derivative;
                } else {
                    phi_f += reciprocal * weight;
                    dphi_f += derivative;
                }
            }
            psi[row] = psi_f;
            phi[row] = phi_f;
            dpsi[row] = dpsi_f;
            dphi[row] = dphi_f;
            f[row] = rho_f - psi_f - phi_f;
            df[row] = dpsi_f + dphi_f;
        }
    }
    else
    {

        memset(dpsi, 0, sizeof(double)*kRows);
        memset(dphi, 0, sizeof(double)*kRows);

        memset(psi, 0, sizeof(double)*kRows);
        memset(phi, 0, sizeof(double)*kRows);

        for(int row = 0; row < kRows; ++row)
        {
            for(int col = 0; col < kCols; ++col)
            {
                double temp =
                    d[org[row]] - d[col] + tau[row];

                temp = 1.0 / temp;

                K1[col + row*kCols] = temp;
                K2[col + row*kCols] = temp;
            }
        }

        // K1 = tril(K)
        // K2 = triu(K,1)

        for(int row = 0; row < kRows; ++row)
        {
            for(int col = 0; col < kCols; ++col)
            {
                if(row < col)
                    K1[col + row*kCols] = 0.0;
                else
                    K2[col + row*kCols] = 0.0;
            }
        }

        // PSI and PHI: DGEMV

        cblas_dgemv(CblasRowMajor,CblasNoTrans,kRows,kCols,1.0,K1,kCols,v2_arr,1,0.0,psi,1);
        cblas_dgemv(CblasRowMajor,CblasNoTrans,kRows,kCols,1.0,K2,kCols,v2_arr,1,0.0,phi,1);

        for(int i = 0; i < kRows; ++i)
        {
            f[i] = rho - psi[i] - phi[i];
        }

        for(int row = 0; row < kRows; ++row)
        {
            for(int col = 0; col < kCols; ++col)
            {
                size_t idx =
                    static_cast<size_t>(row)*kCols + col;

                K1[idx] *= K1[idx];
                K2[idx] *= K2[idx];
            }
        }


        cblas_dgemv(CblasRowMajor,CblasNoTrans,kRows,kCols,1.0,K1,kCols,v2_arr,1,0.0,dpsi,1);
        cblas_dgemv(CblasRowMajor,CblasNoTrans,kRows,kCols,1.0,K2,kCols,v2_arr,1,0.0,dphi,1);

        for(int i = 0; i < kRows; ++i)
        {
            df[i] = dpsi[i] + dphi[i];
        }
    }
}
    #if ROOTFINDER_STATS
        // iteration_eval_time_ns.fetch_add(
        //     std::chrono::duration_cast<std::chrono::nanoseconds>(
        //         std::chrono::steady_clock::now() - iteration_eval_start).count());
    long long eval_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - iteration_eval_start).count();
    iteration_eval_time_ns.fetch_add(eval_dt);
    if (use_fp32) { fp32_eval_ns.fetch_add(eval_dt); fp32_roots.fetch_add(kRows); }
    else          { fp64_eval_ns.fetch_add(eval_dt); fp64_roots.fetch_add(kRows); }
    #endif

	pd_size = kRows;           
        

        const auto iteration_update_start = std::chrono::steady_clock::now();
        // **adaptive FMM iterations**        
        // std::vector<double> res(pd_size);

        for(unsigned int i = 0 ; i <(unsigned)pd_size; ++i)
            res[i] = rho + std::abs(psi[i]) + std::abs(phi[i]);

        double nJ2 = 0;
        if(iter_ct > 0)
            nJ2 = J2.size();        
        
        J2.clear();
        for(unsigned int i = 0; i <(unsigned)pd_size; ++i)       
            if(std::abs(f[i]) > (C*n*eps_it*(std::max(res[i], alpha))))
                J2.push_back(i);         
        
        const bool small = J2.size() <= (use_fp32 ? 0.10 : 0.01) * n;

        #if MIXED_MODE == 1
        if(iter_ct > 0 && (small || std::abs(nJ2 - (double)J2.size()) < 0.01 * n))
            Flag = Flag - 1;
        #endif

        if(use_fp32 && (small || iter_ct + 1 >= FP32_ITERATIONS))
            use_fp32 = false;

        if(iter_ct == 5 || (iter_ct < 5 && Flag == 0))
            percent = J2.size() / (n-1);
        


        // **update  upper and lower bounds**
        I_B.clear();     
        std::vector<int> II;
        I1.reserve(pd_size);
        for(unsigned int i = 0; i <(unsigned)pd_size; i++)
        {            
            if(f[i] < 0){
                //I_B.push_back(i);
                xlb[i] = std::max(tau[i], xlb[i]);
            }
            else{
                //II.push_back(i);
                xub[i] = std::min(tau[i], xub[i]);
            }
        }

        // **swtch = 1 : fixed weight method**
        // **swtch = 0 : middle way method**
        // std::vector<int> Iswtch;
        // Iswtch.reserve(pd_size);
        Iswtch.clear();
        if(iter_ct > 0)
        {
            for(unsigned int i = 0; i <(unsigned)pd_size; ++i)
            {
                if((pref[i]*f[i] > 0) & (std::abs(pref[i]) > abs(f[i]) / 10))
                    Iswtch.push_back(i);
            }

            for(unsigned int i = 0; i <(unsigned)Iswtch.size(); ++i)
            {
                swtch[Iswtch[i]] = -swtch[Iswtch[i]] + 1;
            }

        }



        // **quadratic equation coefficients**
        a.clear();
        b.clear(); 
        // a = ((d1 - x) + (d2 - x)) .* f - (d1 - x) .* (d2 - x) .* df;
        // b = (d1 - x) .* (d2 - x) .* f;
        for(unsigned int i = 0; i <(unsigned)pd_size; ++i)
        {
            double temp_var = ( (d1[i]-x[i]) + (d2[i]-x[i]) ) * f[i] - (d1[i]-x[i]) * (d2[i]-x[i]) * df[i];
            a.push_back(temp_var);

            temp_var = (d1[i]-x[i]) * (d2[i]-x[i]) * f[i];
            b.push_back(temp_var);
        }

        // std::vector<double>c(n-1, 0);
        if(iter_ct > 0)
        {
            // std::vector<double> c0(pd_size);
            // std::vector<double> c1(pd_size);
            assert(swtch.size() == pd_size);
            for(unsigned int i = 0; i < (unsigned)pd_size; ++i)
            {

                double temp = -(d1[i]-x[i]) * dpsi[i] - (d2[i]-x[i]) * dphi[i] + f[i];
                c0[i] = temp;

                temp = 0;
                if(f0[i] >= 0)
                    temp = -1*( (d2[i] - x[i]) * df[i] + (v1[i]*v1[i]) * (d1[i]- d2[i]) / std::pow((d1[i]-x[i]), 2));
                else
                    temp = -1*((d1[i] - x[i]) * df[i] + (v2[i]*v2[i])*(d2[i]-d1[i]) / std::pow((d2[i]-x[i]), 2));

                temp = temp + f[i];
                c1[i] =temp;

            }
            for(unsigned int i = 0; i <(unsigned)swtch.size(); ++i)
            {
                if(swtch[i] == 0)
                    c[i] = c0[i];
                else
                    c[i] = c1[i];

            }
        }

        else
        {
            for(unsigned int i = 0; i <(unsigned)pd_size; ++i)
            {
                double temp;
                if(f0[i]>=0)
                    temp = -1*( (d2[i] - x[i]) * df[i] + (v1[i]*v1[i]) * (d1[i]- d2[i]) / ( (d1[i]-x[i]) * (d1[i]-x[i]) ));
                else
                    temp = -1*( (d1[i] - x[i]) * df[i] + (v2[i]*v2[i])*(d2[i]-d1[i]) / ((d2[i]-x[i]) * (d2[i]-x[i])));

                temp = temp + f[i];
                c[i] = temp;
            }
        }



        // **eta : update root**
        // std::vector<double>eta(n-1, 0);
        I1.clear();
        I2.clear();
        for(unsigned int i = 0; i < a.size(); ++i)
        {
            if(a[i]>0){
                I1.push_back(i);
                eta[i] = (2*b[i]) / ( a[i] + std::sqrt(std::abs( (a[i] * a[i]) - 4 * b[i]*c[i]) ) );   
            }
            else{
                I2.push_back(i);
                eta[i] = (a[i] - std::sqrt(std::abs((a[i] * a[i]) - 4*b[i]*c[i]))) / (2*c[i]);
            }
        }    
        
        // std::vector<int> Ic; //handle corner case ?
        // Ic.reserve(c.size());
        Ic.clear();
        for(unsigned int i = 0 ; i <(unsigned)c.size(); i++)
        {
            if(std::abs(c[i]) == 0)
                Ic.push_back(i);
        }

        if(Ic.size() != 0)
        {

            // std::vector<int> Ia;
            // Ia.reserve(Ic.size());
            Ia.clear();
            for(unsigned int i = 0; i <(unsigned)Ic.size(); i++)
            {
                if(std::abs(a[Ic[i]]) == 0)
                    Ia.push_back(i);
            }

            if(Ia.size() != 0)
            {
                I_B.clear();
                for(unsigned int i = 0; i <(unsigned)Ia.size(); ++i)
                {
                    double temp = Ic[Ia[i]];
                    I_B.push_back(temp);
                }

                for(unsigned int i = 0; i<(unsigned)I_B.size(); i++)
                {
                    double temp;
                    if(f0[I_B[i]] >= 0)
                    {
                        temp = tempvSqr[I_B[i]] + std::pow((d[I_B[i]+1] - x[I_B[i]]), 2) * (df[I_B[i]] - tempvSqr[I_B[i]] / (std::pow((d[I_B[i]] - x[I_B[i]]), 2)));                         
                    }
                    else
                    {
                        temp = tempvSqr[I_B[i]+1] + std::pow((d[I_B[i]] - x[I_B[i]]), 2.0) * (df[I_B[i]] - tempvSqr[I_B[i]+1] / std::pow((d[I_B[i]+1] - x[I_B[i]]),2.0));
                    }
                    a[I_B[i]] = temp;
                }             
            }

            for(unsigned int i = 0; i <(unsigned)Ic.size(); ++i)
            {
                eta[Ic[i]] = b[Ic[i]] / a[Ic[i]];
            }
        }



        // **f*eta should be negative, otherwise run a newton step**        

        for(unsigned int i = 0; i <(unsigned)(n-1); i++)
        {
            if(f[i]*eta[i] >= 0){               
                eta[i] = -f[i] / df[i];
            }
        }       


        //**bound check with bisection safeguard**
        // std::vector<double> tmp;
        tmp.clear();
        for(unsigned int i = 0; i <(unsigned)tau.size(); ++i){
            double temp = tau[i] + eta[i];
            tmp.push_back(temp);
        }

        //  I = find( tmp<xlb | tmp>xub | tmp==0 | tmp.*xub<0 | tmp.*xlb<0 | isnan(tmp) );
        
        for(unsigned int i = 0; i <(unsigned)tmp.size(); ++i)
        {
            if((tmp[i] < xlb[i]) | (tmp[i] > xub[i]) | (tmp[i] == 0) | (tmp[i]*xub[i] < 0) | (tmp[i]*xlb[i] < 0) | (std::isnan(tmp[i])))
            {                
                double temp = (f[i] >= 0) ? xlb[i] : xub[i];        
                temp = temp - tau[i];
                eta[i] = temp / 2;
            }
        }  

        // **update root** 
        for(unsigned int i = 0; i <(unsigned)tau.size(); i++){
            tau[i] = tau[i] + eta[i];
            x[i] = tau[i] + d[org[i]];
        }
        
   
        iter_ct = iter_ct + 1;
        f_prev.insert(f_prev.begin(),f,f+pd_size);  
        #if ROOTFINDER_STATS
        iteration_update_time_ns.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - iteration_update_start).count());
        #endif
        //end of while loop
    }
   
    
	 
    if(n < N)
    {
        delete[] dpsi;
        delete[] dphi;
        delete[] df;
    }
    else
    {
        delete[] psi;
        delete[] dpsi;
        delete[] df;
    }
    
    
    // **check residual after MAX_ITER iterations**
    //psi = new double[kRows];
    //phi = new double[kRows];

    //memset(psi,0,sizeof(double)*kRows);
    //memset(phi,0,sizeof(double)*kRows);
    // Release FP32 workspace.
// Final residual verification uses FP64.

    delete[] v2f;
    delete[] dfl;

    delete[] dorgf;

    if(FMM_ITER)
    {

        if(n >=N){
		/*char fname[64];
		sprintf(fname,"trifmminput_call4_iter0.txt");
		std::ofstream txtOut;
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		txtOut<<"50\n";// dummy. to satify matlab load("") command.
		txtOut<<"50\n";// dummy. to satify matlab load("") command.
		txtOut<<r<<"\n";
		txtOut.close();
		printArray(&x,1,org_size,fname);
		double* tempddata=d.data();
		printArray(&tempddata,1,dSize,fname);
		printArray(&(v2_arr),1,org_size+1,fname);
		tempddata=tau.data();
		printArray(&(tempddata),1,org_size,fname);
    		txtOut.open(fname, std::ofstream::out | std::ofstream::app);
		for(int i=0;i<org_size;i++)
			txtOut<<org[i]<<"\n";
		txtOut.close();*/


            //trifmm1dlocal shift
            double * z = trifmm1d_local_shift(r, x, d.data(), v2_arr, tau.data(), org, 1, org_size, dSize, 1);
            
	    /*printArray(&z,1,kRows,"trifmmoutput_call4_iter0_zl.txt");
	    double* tempaddr=z+kRows;
	    printArray(&tempaddr,1,kRows,"trifmmoutput_call4_iter0_zu.txt");*/

            for(unsigned int i = 0; i <(unsigned)kRows; ++i)
              f[i] = rho - z[i] - z[kRows+i];       
           
	    //printArray(&f,1,kRows,"trifmmoutput_call4_iter0_f.txt");
            psi = z; phi = z+kRows;
	    //assert(0);
        }
        else
	{
            int kRows = org_size;
            int kCols  = dSize;             
            //double *K = new double[kRows*kCols];

            for(unsigned int row = 0; row <(unsigned)kRows; ++row){
                for(unsigned int col=0; col <(unsigned)kCols; ++col){
                    double temp = d[org[row]] - d[col] + tau[row];
                    temp  = 1 / temp;
                    K1[col+row*(kCols)] = temp;
                    K2[col+row*(kCols)] = temp;
                
                }
            }    
            
            

            //K1 = tril(K), K2 = triu(K,1)
            for(unsigned int row = 0; row <(unsigned)kRows; row++){
                for(unsigned int col = 0; col <(unsigned)kCols; col++){
                    if(row < col)
                        K1[col + row*(kCols)] = 0;
                    else
                        K2[col + row*(kCols)] = 0;
                }
                psi[row] = 0;
                phi [row] = 0;
            }
            

            // cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,kRows,1,kCols,1,K1,kCols,v2_arr,1,0,psi,1);
            // cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,kRows,1,kCols,1,K2,kCols,v2_arr,1,0,phi,1);            
            
            cblas_dgemv(CblasRowMajor,CblasNoTrans,kRows,kCols,1,K1,kCols,v2_arr,1,0,psi,1);
            cblas_dgemv(CblasRowMajor,CblasNoTrans,kRows,kCols,1,K2,kCols,v2_arr,1,0,phi,1);            
    

            for(unsigned int i = 0; i <(unsigned)kRows; i++)
                f[i] = rho-psi[i]-phi[i];


            //delete[] K;
	        delete[] K1;
	        delete[] K2;
         //end of inner else block   
        }
        pd_size = kRows;
        
	residual.clear(); 
        J2.clear();
        // std::vector<double> res(pd_size);
        for(unsigned int i = 0; i <(unsigned)pd_size; ++i){
            res[i] = (rho + std::abs(psi[i]) + std::abs(phi[i]));
            residual.push_back(std::abs(f[i]));
            if(std::abs(f[i]) > C*n*eps*std::max(res[i],alpha))
                J2.push_back(i);
        }
     
        if(n > N0){
            // printf("Roofinder: continue to iterate");
        }
        delete[] psi;
        if(n<N)    
		delete[] phi;
	//if n>=N, need not delete phi because it is an offset into psi
	
    //end of outer if block    
    }

    else{
        if(n > N0){
            // printf("rootfinder: continue to iterate");
        }
            //add print statements for continuing iterations
        J2.clear();
        for(int i = 0; i < (n-1); ++i)
            J2.push_back(i);

    //end of outer else block      
    }




/*
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%% find roots x(J2) %%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
*/
    std::vector<double> QJ(n, 0);
    
    for(unsigned int k = 0; k < J2.size(); k++)
    {
        int current_i = J2[k];
      
        double w;
        double org0;

        std::vector<double>delta;        
        delta.reserve(dSize);
        double ub,lb = 0;       
        double dw, erretm;
        double x0;

        x0 = d0[current_i] / 2;

        for(unsigned int j = 0; j <(unsigned)dSize; j++)
            delta.push_back(d[j] - d[current_i]);

        double w0 = rho + PSI_1(v, x0, current_i, delta) + PHI_1(v, x0, current_i, v.size(), delta);

        if(w0 >= 0){
            org0 = current_i;
            org[current_i] = org0;
            ub = delta[current_i+1] / 2;
            lb = 0;
            if((lb < tau[current_i]) && (tau[current_i] <= ub))
                x0 = tau[current_i];
            else
                x0 = (ub + lb) / 2;

        }
        else if(w0 < 0){
            org0 = current_i + 1;
            org[current_i] = org0;
            delta.clear(); 
            for(unsigned int iter = 0; iter <(unsigned)dSize; iter++) 
                delta.push_back(d[iter] - d[current_i+1]);
            ub = 0;
            lb = delta[current_i] / 2;
            if((lb < tau[current_i]) && (tau[current_i] < ub))
                x0 = tau[current_i];
            else
                x0 = (ub + lb) / 2;
        }



        //** shift origin according to the newly created f0(i) **
        /*
        %     org0 = org(i);      
        %     delta = d - d(org0);
        %     x0 = tau(i);
        %     ub = xub(i);
        %     lb = xlb(i);
        */


        //**initial lower and upper bound**
        double ub0 = ub;
        double lb0 = lb;



        //**rational inerpolation**
        double psi0 = PSI_1(v, x0, current_i, delta);
        double phi0 = PHI_1(v, x0, current_i, n, delta);
        double dpsi0 = DPSI_1(v, x0, current_i, delta);
        double dphi0 = DPHI_1(v, x0, current_i, n, delta);

        w = rho + (psi0 + phi0);
        dw = dpsi0 + dphi0;

        if(stop_criteria == 0) {assert(0);} //TODO?
             
        else  if(stop_criteria == 1)
            erretm = C * n * (rho + std::abs(psi0) + std::abs(phi0));

        iter_ct = 0;
        double swtch_2 = 1;
        
        double prew;
        while(std::abs(w) > erretm * eps){
            

            // **maximal iterations**
            if (iter_ct >= MAX_ITER){
                if(display_warning){
                    // printf("root does not converge");
                }
                break;
            }


            //**update upper and lower bounds**
            if (w >= 0)
                ub = ub > x0 ? x0 : ub;                
            else
                lb = lb > x0 ? lb : x0;               


            
            //swtch_2 = 1 : fixed weight method
            //swtch_2 = 0 : middle way method
            if (iter_ct > 0)
                if((prew * w > 0) && (std::abs(prew) > std::abs(w) / 10))
                    swtch_2 = -swtch_2 + 1;


            
            //Quadratic equation coefficients
            double A = (delta[current_i] - x0 + delta[current_i+1] -x0) * w - (delta[current_i] - x0)*(delta[current_i+1] - x0) * dw;
            double B = (delta[current_i] - x0) * (delta[current_i+1] - x0) * w;
            double c;
            double eta;
            if(swtch_2 == 0)
                c = - (delta[current_i] - x0) * DPSI_1(v,x0,current_i,delta) - (delta[current_i+1] - x0) * DPHI_1(v, x0, current_i, n, delta) + w ;
            else if (swtch_2 == 1)
            {
                if(org0 == current_i)
                    c = -(delta[current_i+1] - x0) * dw - (tempvSqr[current_i]) * (delta[current_i] - delta[current_i+1]) / std::pow((delta[current_i] - x0), 2) + w;
                else if(org0 == current_i + 1)
                    c = -(delta[current_i] - x0) * dw - (tempvSqr[current_i + 1]) * (delta[current_i+1] - delta[current_i]) / std::pow((delta[current_i+1] - x0), 2) + w;    
            }

            //eta :: **root update**
            if (abs(c) == 0){  // handle corner case : c==0
                if(abs(A) == 0){
                    if(org0 == current_i)
                        A = (tempvSqr[current_i]) + std::pow((delta[current_i+1] - x0), 2) * (dw - tempvSqr[current_i] / std::pow((delta[current_i] - x0), 2));
                    else if (org0 == current_i + 1)
                        A = (tempvSqr[current_i+1]) + std::pow((delta[current_i] - x0), 2) * (dw - (tempvSqr[current_i + 1]) / std::pow((delta[current_i+1] - x0), 2));
                }
                eta = B / A;   
            }
            else{

                if(A <= 0)
                    eta = (A - std::sqrt(std::abs((A*A) - 4*B*c))) / (2*c);
                else
                    eta = 2*B / (A + std::sqrt(std::abs(A*A - 4*B*c)));
            }

            // ** f*eta should be negative, otherwise run a newton step **
            if(w*eta >= 0)
                eta = -w / dw;
            
            // **check if updated root lies in the [lb, ub]**
            if(((x0 + eta) < lb) || ((x0 + eta) > ub) || ((x0 + eta) <= lb0) || ((x0 + eta) >= ub0)){
                if(w >= 0)
                    eta = (lb - x0) / 2;
                else
                    eta = (ub - x0) / 2;
            }

            //**update root**
            x0 = x0 + eta;



            //**for next iteration**
            iter_ct = iter_ct + 1;
            prew  = w;
            psi0  = PSI_1(v, x0, current_i, delta);
            phi0  = PHI_1(v, x0, current_i, n, delta);
            dpsi0 = DPSI_1(v, x0, current_i, delta);
            dphi0 = DPHI_1(v, x0, current_i, n, delta);
                
            w = rho + psi0 + phi0;
            dw = dpsi0 + dphi0;

            if(stop_criteria == 0){
                //later   
            } 
            else if(stop_criteria == 1)
                erretm = C * n* (rho + std::abs(psi0) + std::abs(phi0));               
                   
        }

        if(record){
            residual[current_i] = std::abs(w);
            erretms[current_i]  = std::abs(erretm);
            iter[current_i]     = iter_ct;
        }


        // i^th root and eigenvector
        if(org0 == current_i){
            tau[current_i] = x0;
            x[current_i]   = x0 + d[current_i];
        }
        else if(org0 == current_i+1){
            tau[current_i] = x0;
            x[current_i]   = x0 + d[current_i+1];
        }        
    }



/*
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%% find n^th root %%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
*/
   
   //delta = d - d(n);
    vector<double> delta;
    delta.reserve(dSize);
    for(unsigned int iter = 0; iter < dSize; iter++){
        double temp = d[iter] - d[dSize - 1];
        delta.push_back(temp);
    }

    //initial guess
    double x0 = 1 / (2 * rho);
    double lb0  = 0;
    double w = rho + PSI_2(v, x0, delta) + PHI_2(v, x0, delta);
    double c_ = w - (tempvSqr[n-2]) / (delta[n-2] - x0) - (tempvSqr[n-1]) / (delta[n-1] - x0);       
    double A, B, lb, ub,dw,erretm,eta_;

    if(w <= 0){
        double temp = (tempvSqr[n-2]) / (1 / rho - delta[n-2]) + (tempvSqr[n-1])*rho;
        if(c_ <= temp)
            x0 = 1 / rho;
        
        else{
            A = c_ * delta[n-2] + (tempvSqr[n-2]) + (tempvSqr[n-1]);
            B = -(tempvSqr[n-1])*delta[n-2];

            if(A < 0)
                x0 = 2*B / (std::sqrt(std::abs(A*A + 4*B*c_)) - A); 
            else
                x0 = (A + std::sqrt(std::abs(A*A + 4*B*c_))) / (2*c_);
        }

        lb = 1 / (2 * rho);
        ub = 1 / rho;
    }
    else
    {
        A = c_*delta[n-2] + (tempvSqr[n-2]) + (tempvSqr[n-1]);        
        B = - (tempvSqr[n-1]) * delta[n-2];
        if(A < 0)
            x0 = 2*B / (std::sqrt(std::abs(A*A + 4*B*c_))-A);
        else
            x0 = (A + std::sqrt(std::abs(A*A + 4*B*c_))) / (2*c_);

        lb = 0;
        ub = 1 / (2*rho);
    }



    //**rational interpolation**
    double psi0 = PSI_2(v, x0, delta);
    double phi0 = PHI_2(v, x0, delta);
    double dpsi0 = DPSI_2(v,x0,delta);
    double dphi0 = DPHI_2(v, x0, delta);
    w = rho + psi0 + phi0;
    dw = dpsi0 + dphi0;

    if(stop_criteria == 0){
        //TODO:later
	assert(0);
    }

    else if(stop_criteria == 1)
        erretm = C * n* (rho + std::abs(psi0) + std::abs(phi0));
    
    iter_ct = 0;
    while (std::abs(w) > erretm*eps)
    {
        //**maximum iterations**
        if(iter_ct >= MAX_ITER){
            if(display_warning)
                // printf("root doesn't converge");
            break;
        }


        //**update upper and lower bounds**
        if(w >= 0)
            ub = std::min(ub, x0);
        else
            lb = std::max(lb, x0);
        


        //calculate new root 
        A = (delta[n-2] - x0 + delta[n-1] - x0) * w - (delta[n-2] - x0) * (delta[n-1] - x0)* dw;
        B = (delta[n-2] - x0) * (delta[n-1]-x0) *w;
        c_ = -(delta[n-2] - x0) * DPSI_2(v,x0,delta) - (delta[n-1] - x0) * DPHI_2(v,x0,delta) + w;
        c_ = std::abs(c_);
        if(c_ == 0)
            eta_ = ub - x0;
        else{
            if(A >= 0)
                eta_ = (A + std::sqrt(std::abs(A*A - 4*B*c_))) / (2*c_);
            else
                eta_ = 2*B / (A - std::sqrt(std::abs(A*A - 4*B*c_)));
        }



        // ** f*eta should be negative, otherwise run a Newton step**
        if(w*eta_ >= 0)
            eta_ = -w / dw;


        
        // **check if updated root lies in the [lb, ub]**
        if((x0 + eta_) < lb || ((x0 + eta_) > ub) || ((x0 + eta_) <= lb0))
        {
             if(w >= 0)
                eta_ = (lb-x0) / 2;
            else
                eta_ = (ub-x0) / 2;
        }
        

        //**update root**
        x0 = x0 + eta_;


        // **for next iteration**
        psi0 = PSI_2(v, x0, delta);
        phi0 = PHI_2(v, x0, delta);
        dpsi0 = DPSI_2(v, x0, delta);
        dphi0 = DPHI_2(v, x0, delta);
        w = rho + psi0 + phi0;
        dw = dpsi0 + dphi0;

        if(stop_criteria == 0){
            //later
        }
        else if(stop_criteria == 1)
            erretm = C * n* (rho + std::abs(psi0) + std::abs(phi0));

            iter_ct = iter_ct + 1;
    }


   // if(record){
        residual[n-1] = std::abs(w);
        erretms[n-1]  = std::abs(erretm);
        iter[n-1] = iter_ct;
    //}
    
    delete [] v2_arr;
    delete [] f0;
    delete [] f;
    // delete[] K1;
    // delete[] K2;

    // delete[] psi;
    // if(n < N) delete[] phi;
    //**n^th root and eigenvector**
    tau.push_back(x0);
    org[n-1] = n-1;
    org_size++;;
    x[n-1]=x0 + d[n-1];
    results->tau = tau;
    results->org = org;
    results->org_size = org_size;
    results->x   = x;
    results->percent = percent;
    #if ROOTFINDER_STATS
    rootfinder_time_ns.fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - rootfinder_start).count());
	#endif
    /*txtOut.open("rootfinder_output.txt", std::ofstream::out | std::ofstream::app);
    txtOut<<n<<"\n";
    txtOut<<tau.size()<<"\n";
    txtOut<<org_size<<"\n";
    for(int i=0;i<n;i++)
	txtOut<<setprecision(12)<<x[i]<<"\n";
    for(int i=0;i<tau.size();i++)
	txtOut<<setprecision(12)<<tau[i]<<"\n";
    for(int i=0;i<org_size;i++)
	txtOut<<org[i]<<"\n";
    txtOut<<percent;
    txtOut.close();*/
    //assert(0);
    return results;
}
