#include "secular.h"
#include<bits/stdc++.h>
#include <assert.h>
#include <vector>
#include <set>
#include<algorithm>
#include<iostream>
#include <cfloat>
#include "eigenmatrix.h"
#include "bsxfun.h"
#include "rootfinder.h"
#include "vhat.h"
#include  "colnorms.h"
using namespace std;

SECU* secular(double *d, int dSize, double *v, int vSize, double N){
/*
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%% roots of secular equation w/ deflation %%%%%
%%%%% 1 + \sum_j (v_j^2 / (lam1_j - lam)) = 0%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
*/

    nonleaf *res = new nonleaf();
    Root *rf_res=NULL;
    SECU *ret = new SECU();
    double *v3_hat=NULL;

    vector<double> tau;
    int *org=NULL;
    int org_size=0;
    double* s3=NULL;
    int s3_size=0;
    vector<double> d3;
    vector<double> v3;
    vector<double> J,G;
    double *I=NULL;

    int n2=0;
    int n3=0;
    double percent = 0.0;  

    if(dSize != vSize){
        std::cout<<"diagonal and vector size should be same\n";
        assert(false);
    }

    int n = vSize;

    double dNorm = 0.0, vNorm = 0.0;
    for(int i = 0; i < vSize; ++i){
        dNorm = std::max(dNorm, std::abs(d[i]));
        vNorm = std::max(vNorm, std::abs(v[i]));
    }
    if(dNorm == 0.0) dNorm = 1.0;
    if(vNorm == 0.0) vNorm = 1.0;
    const double tol_v = 8.0 * DBL_EPSILON * vNorm;
    const double tol_d = 8.0 * DBL_EPSILON * dNorm;

    //step 1: deflate small vi
    std::vector<int> Tempt;
    Tempt.reserve(vSize);
    std::vector<int>diff;
    diff.reserve(vSize);
    std::vector<double> Lam1;
    std::vector<double>d2;
    std::vector<double>v2;

    for(int i = 0; i < vSize; ++i)
    {
        if(std::abs(v[i]) < tol_v){        
            Tempt.push_back(i);
            Lam1.push_back(d[i]);
        } else {
            diff.push_back(i);
            d2.push_back(d[i]);
            v2.push_back(v[i]);
        }
    }

    std::vector<double> Lam2;
    double* Lam3=NULL;

    int n1 = Tempt.size();

    for(int i = 0; i < diff.size(); ++i){
        Tempt.push_back(diff[i]);
    }

    // step 2: deflate close eigenvalues
    double *v2c = new double[v2.size()];
    int v2c_size = v2.size();

    if(n1 < n){
       for(int i = 0; i < v2.size(); ++i){
           v2c[i] = v2[i] / abs(v2[i]);
           v2[i] = abs(v2[i]);
       }

        vector<pair<double,int>> vP;
        vP.reserve(d2.size());
        for(int i = 0; i < d2.size(); ++i){
            vP.push_back(make_pair(d2[i],i));
        }

        sort(vP.begin(),vP.end());

        I = new double[d2.size()];

        for(int i = 0; i < d2.size(); i++){
            d2[i] = vP[i].first;
            I[i] = vP[i].second;
        }

        vector<double> tempV2(v2);
        for(int i = 0 ;i < v2.size(); ++i)
            v2[i] = tempV2[vP[i].second];

        int p=0;
        std::vector<int>Jc;
        Jc.reserve(n-n1);
        for(int j = 1; j < d2.size(); j++){
            double s   = v2[p];
            double c   = v2[j];
            double tau = sqrt((c*c)+(s*s));
            double t   = d2[j] - d2[p];
            c          = c / tau;
            s          = s / tau;

            if(abs(t*c*s) < tol_d){        
                v2[p] = 0;
                v2[j] = tau;
                t     = ((c*c)*(d2[p])) + ((s*s)*(d2[j]));
                d2[j] = (s*s)*(d2[p]) + (c*c)*(d2[j]);
                d2[p] = t;

                G.push_back(p);
                G.push_back(j);
                G.push_back(c);
                G.push_back(s);
                J.push_back(p);
                Lam2.push_back(d2[p]);
                p = j;
            }
            else{
                Jc.push_back(p);
                d3.push_back(d2[p]);
                v3.push_back(v2[p]);
                p = j;
            }
        }
        Jc.push_back(p);
        d3.push_back(d2[p]);
        v3.push_back(v2[p]);

        n2 = J.size();
        n3 = n-n1-n2;

        for(int i = 0; i < Jc.size(); ++i){
            J.push_back(Jc[i]);
        }

        if(n3){
            rf_res = rootfinder(d3, v3, N);
            Lam3 = rf_res->x;
            tau = rf_res->tau;
            org = rf_res->org;
            org_size = rf_res->org_size;
            percent = rf_res->percent;
            v3_hat = vhat(d3, Lam3, org, org_size, tau, v3, N);
            s3 = colnorms(d3, Lam3, tau, org, org_size, v3_hat,N);
            s3_size=org_size;
            delete rf_res;   
        }
    }

    int lamSize = Lam1.size() + Lam2.size() + org_size;
    double *Lam = new double[lamSize];

    double *pointLam = Lam;
    memcpy(pointLam, Lam1.data(), sizeof(double)*Lam1.size());
    pointLam = Lam + Lam1.size();
    memcpy(pointLam, Lam2.data(), sizeof(double)*Lam2.size());
    pointLam = Lam + Lam1.size() + Lam2.size();
    if(Lam3)
    memcpy(pointLam, Lam3, sizeof(double)*org_size);

    if(n1 < n){

        res->QC[0] = v3_hat;
        res->qcSizes[0] = make_pair(org_size, 1);

        res->QC[1] = s3;
        res->qcSizes[1] = make_pair(s3_size, 1);

        double *d33 = new double[d3.size()];
        memcpy(d33, &d3[0], sizeof(double)*d3.size());
        res->QC[2] = d33;
        res->qcSizes[2] = {d3.size(), 1};

        res->QC[3]=Lam3;
        if(Lam3)
            res->qcSizes[3] = std::make_pair(org_size,1);
        else
            res->qcSizes[3] = std::make_pair(0,1);

        double *tau1 = new double[tau.size()];
        memcpy(tau1, &tau[0], sizeof(double)*tau.size());
        res->QC[4] = tau1;
        res->qcSizes[4] = {tau.size(), 1};

        res->Org = org;
        res->qcSizes[5] = {org_size, 1};

        res->I = I;
        res->ISize = {d2.size(),1};

        double *G1 = new double[G.size()];
        memcpy(G1, &G[0], sizeof(double)*G.size());
        res->G = G1;
        res->GSize = {G.size(), 1};

        double *J1 = new double[J.size()];
        memcpy(J1, &J[0], sizeof(double)*J.size());
        res->J = J1;
        res->JSize = {J.size(), 1};

        int *T = new int[Tempt.size()];
        memcpy(T, Tempt.data(), sizeof(int)*Tempt.size());
        res->T = T;
        res->TSize = {Tempt.size(), 1};

        res->v2c = v2c;
        res->v2cSize = {v2c_size,1};

        res->n = n;
        res->n1 = n1;
        res->n2 = n2;
        res->n3 = n3;
        ret->Q = res;
        ret->Lam = Lam;

        return ret;
    }
    else
    {
        // printf("comes here\n");
        if(Lam3)
            delete [] Lam3;
        delete [] v2c;  
        res->JSize = {0,0};
        res->GSize = {0,0};
        res->ISize = {0,0};

        for(int i = 0; i < 6; i++)
            res->qcSizes[i] = make_pair(0,0);

        res->v2cSize = make_pair(0,0);
        int *T = new int[Tempt.size()];
        memcpy(T, &Tempt[0], sizeof(int)*Tempt.size());

        res->T = T;
        res->TSize = {Tempt.size(), 1};
        res->n = n;
        res->n1 = n1;
        res->n2 = 0;
        res->n3 = 0;
        ret->Q = res;
        ret->Lam = Lam;
        ret->percent = percent;
    }

    return ret;
}