#include <bits/stdc++.h>
#include <lapack.h>
#include <lapacke.h>
using namespace std;

int main(int argc, char* argv[]){
    if (argc != 6) {
        cerr << "Usage: " << argv[0] << " [matrix_file] [n] [eigenvalues_file] [eigenvector_file] [eigen_order_file]\n";
        return 1;
    }

    string infile = argv[1];
    long n = std::atoll(argv[2]);
    string eigvalfile = argv[3];
    string eigvecfile = argv[4];
    string eigordfile = argv[5];

    if (n <= 0) {
        cerr << "Matrix size must be positive\n";
        return 1;
    }

    vector<double> A(n*n);
    vector<double> wr(n);
    vector<double> VR(n * n);
    vector<int> isuppz(2 * n);

    ifstream fil(infile);
    if (!fil) {
        cerr << "Error opening matrix file: " << infile << '\n';
        return 1;
    }
    for(int j = 0;j < n;j++){
        for(int i = 0;i < n;i++){
            if(!(fil>>A[i + j*n])){
                cerr<<"Error Reading matrix\n";
                return 1;
            }
        }
    }
    fil.close();

    ifstream ei(eigvalfile);
    if (!ei) {
        cerr << "Error opening eigenvalue file: " << eigvalfile << '\n';
        return 1;
    }
    vector<double> eigval(n);
    for(int i = 0;i < n;i++){
        if(!(ei>>eigval[i])){
            cerr << "Error reading eigenvalue file: " << eigvalfile << '\n';
            return 1;
        }        
    }
    ei.close();

    ifstream ev(eigvecfile);
    if (!ev) {
        cerr << "Error opening eigenvector file: " << eigvecfile << '\n';
        return 1;
    }
    vector<vector<double>> eigvec(n, vector<double>(n));
    for(int i = 0;i < n;i++){
        for(int j = 0;j < n;j++){
            if(!(ev>>eigvec[i][j])){
                cerr << "Error reading eigenvector file: " << eigvecfile << '\n';
                return 1;
            }        
        }
    }
    ev.close();

    ifstream eo(eigordfile);
    if (!eo) {
        cerr << "Error opening eigen-order file: " << eigordfile << '\n';
        return 1;
    }
    vector<int> eigorder(n);
    for(int i = 0; i < n; ++i){
        if(!(eo >> eigorder[i]) || eigorder[i] < 0 || eigorder[i] >= n){
            cerr << "Error reading eigen-order file: " << eigordfile << '\n';
            return 1;
        }
    }
    eo.close();

    string matrixName = infile.substr(infile.find_last_of("/\\") + 1);
    ofstream fp("result_" + matrixName);
    if (!fp) {
        cerr << "Error creating result file for matrix: " << infile << '\n';
        return 1;
    }
    fp << fixed << setprecision(15);

    int eigenvalueCount = 0;
    int info = LAPACKE_dsyevr(LAPACK_COL_MAJOR, 'V', 'A', 'U', n, A.data(), n, 0.0, 0.0, 0, 0, 0, &eigenvalueCount,wr.data(), VR.data(), n, isuppz.data());
    if(info != 0){
        cerr<<"LAPACKE error"<<info<<"\n";
        return 1;
    }
    if(eigenvalueCount != n){
        cerr<<"Unexpected number of eigenpairs: "<<eigenvalueCount<<"\n";
        return 1;
    }
    multimap<double, int> lapackEigenpairs;
    for(int column = 0; column < n; ++column){
        lapackEigenpairs.emplace(wr[column], column);
    }

    double eps = 1e-6;
    const bool checkEigenvectorCorrelation = true;
    auto lapackPair = lapackEigenpairs.begin();
    for(int i = 0; i < n; ++i, ++lapackPair){
        int computedIndex = eigorder[i];
        int referenceIndex = lapackPair->second;
        double computedEigenvalue = eigval[computedIndex];
        double referenceEigenvalue = lapackPair->first;
        double eigenvalueError = abs(computedEigenvalue - referenceEigenvalue);
        double eigenvalueScale = max({1.0, abs(computedEigenvalue), abs(referenceEigenvalue)});
        if((eigenvalueError > eps * eigenvalueScale)){
            fp << i + 1 << " EIGENVALUE DIVERGENCE: computed "
               << computedEigenvalue << " reference " << referenceEigenvalue
               << " error " << eigenvalueError << '\n';
        }

        if (checkEigenvectorCorrelation) {
            double dot = 0.0;
            double computedNorm = 0.0;
            double referenceNorm = 0.0;
            for(int row = 0; row < n; ++row){
                double computed = eigvec[row][i];   // <-- fixed
                double reference = VR[row + referenceIndex * n];
                dot += computed * reference;
                computedNorm += computed * computed;
                referenceNorm += reference * reference;
            }

            double correlation = abs(dot) / sqrt(computedNorm * referenceNorm);
            // double bestCorrelation = 0.0;
            // int bestReferenceIndex = -1;
            // for(int candidate = 0; candidate < n; ++candidate){
            //     double candidateDot = 0.0;
            //     double candidateNorm = 0.0;
            //     for(int row = 0; row < n; ++row){
            //         double computed = eigvec[row][i];   // <-- fixed
            //         double reference = VR[row + candidate * n];
            //         candidateDot += computed * reference;
            //         candidateNorm += reference * reference;
            //     }
            //     double candidateCorrelation = abs(candidateDot) /
            //         sqrt(computedNorm * candidateNorm);
            //     if(candidateCorrelation > bestCorrelation){
            //         bestCorrelation = candidateCorrelation;
            //         bestReferenceIndex = candidate;
            //     }
            // }

            if(1 or (1.0 - correlation > 1e-8)){
                fp << i + 1 << " EIGENVECTOR DIVERGENCE: correlation "
                   << correlation << '\n';
                // double computedScale = sqrt(computedNorm);
                // double referenceScale = sqrt(referenceNorm);
                // fp << "computed:";
                // for(int row = 0; row < n; ++row)
                //     fp << ' ' << eigvec[row][i] / computedScale;
                // fp << '\n' << "lapack:";
                // for(int row = 0; row < n; ++row)
                //     fp << ' ' << VR[row + referenceIndex * n] / referenceScale;
                // fp << '\n';
            }
        }
    }
    

    
    fp.close();

    return 0;
}