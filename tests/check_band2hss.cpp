#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <iomanip>

#include "../src/band2hss.h"
#include "../src/NPart.h"
#include "../src/BinTree.h"

using namespace std;

// Reconstruct dense matrix from band storage AA of size (2*w+1)*n
// void band_to_dense(const double* AA, int n, int w, double* Aout){
//     int rows = 2*w + 1;
//     int stride = n;
//     for(int r=0;r<n;r++){
//         for(int c=0;c<n;c++){
//             int delta = r - c;
//             if(abs(delta) <= w){
//                 int idx = (delta + w) * stride + c;
//                 Aout[r*n + c] = AA[idx];
//             } else {
//                 Aout[r*n + c] = 0.0;
//             }
//         }
//     }
// }

int main(){
    int n = 32;         // matrix size (small for test)
    int w = 2;          // half-bandwidth
    int block_size = 4; // NPart block size (leaf block rows)

    // build a deterministic banded dense matrix
    vector<double> A(n*n, 0.0);
    for(int r=0;r<n;r++){
        for(int c=0;c<n;c++){
            if(abs(r-c) <= w){
                // deterministic value
                A[r*n + c] = r + c;
            }
        }
    }

    // build band-storage AA: layout (2*w+1) rows, n columns
    int aSize = n* n;
    double* AA = new double[aSize];
    for(int i=0;i<aSize;i++) AA[i]=A[i];
    // for(int r=0;r<n;r++){
    //     for(int c=0;c<n;c++){
    //         int delta = r - c;
    //         if(abs(delta) <= w){
    //             int idx = (delta + w) * n + c; // as used in band2hss reading
    //             AA[idx] = A[r*n + c];
    //         }
    //     }
    // }

    // build tree/partition
    BinTree* bt = NULL;
    int *m = NULL;
    int mSize = 0;
    NPart(n, block_size, &bt, &m, mSize);

    // call band2hss
    GEN* res = band2hss(AA, aSize, bt, m, mSize, w);
    if(!res){
        cerr<<"band2hss returned NULL"<<endl;
        return 2;
    }

    int N = bt->GetNumNodes();
    vector<pair<int,int>> l(N);
    for(int i=0;i<N;i++) l[i] = make_pair(0,0);

    // compute index ranges per node (same logic as in t_mat2hsssym.cpp)
    l[0] = make_pair(0, m[0]-1);
    int it = 0, lt = 0;
    for(int i=0;i<N;i++){
        vector<int> ch = bt->GetChildren(i+1);
        if(ch.size() == 0){
            l[i] = make_pair(lt, lt + m[it] - 1);
            lt = l[i].second + 1;
            it++;
        } else {
            l[i] = make_pair(l[ch[0]-1].first, l[ch[1]-1].second);
        }
    }

    // reconstruct dense from AA using same mapping and verify diagonal blocks
    // vector<double> Arec(n*n, 0.0);
    // band_to_dense(AA, n, w, Arec.data());

    double eps = 1e-12;
    bool ok = true;

    for(int i=0;i<N;i++){
        vector<int> ch = bt->GetChildren(i+1);
        if(ch.size() == 0){ // leaf -> expect D at res->D[i]
            auto [r0, r1] = l[i];
            int rows = r1 - r0 + 1;
            int cols = rows;

            // check sizes reported
            if(res->dSizes[i].first != rows || res->dSizes[i].second != cols){
                cerr<<"Size mismatch for D at node "<<i<<": expected ("<<rows<<","<<cols<<") got ("<<res->dSizes[i].first<<","<<res->dSizes[i].second<<")\n";
                ok = false; break;
            }

            double* Dblock = res->D[i];
            if(!Dblock){
                cerr<<"D block NULL at node "<<i<<"\n";
                ok = false; break;
            }

            for(int rr=0; rr<rows; rr++){
                for(int cc=0; cc<cols; cc++){
                    double expected = AA[(r0 + rr)*n + (r0 + cc)];
                    double got = Dblock[cc + rr*cols];
                    if(std::abs(expected - got) > eps){
                        cerr<<fixed<<setprecision(16);
                        cerr<<"Mismatch D at node "<<i<<" row "<<rr<<" col "<<cc<<": expected "<<expected<<" got "<<got<<"\n";
                        ok = false; break;
                    }
                }
                if(!ok) break;
            }
            if(!ok) break;
        }
    }

    // if(ok) cout<<"band2hss diagonal-block check PASSED\n";
    // else cout<<"band2hss diagonal-block check FAILED\n";

    delete[] AA;
    delete[] m;
    delete[] res;
    delete bt;
    return ok ? 0 : 1;
}
