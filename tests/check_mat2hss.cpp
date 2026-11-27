#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <iomanip>

#include "../src/test_mat2hsssym.h"
#include "../src/NPart.h"
#include "../src/BinTree.h"

using namespace std;

int main(){
    int n = 32;
    int block_size = 4;

    // build a deterministic symmetric dense matrix (not just banded)
    vector<double> A(n*n, 0.0);
    for(int r=0;r<n;r++){
        for(int c=r;c<n;c++){
            double val = r*n+c*n;
            A[r*n + c] = val;
            A[c*n + r] = val;
        }
    }

    // build tree/partition
    BinTree* bt = NULL;
    int *m = NULL;
    int mSize = 0;
    NPart(n, block_size, &bt, &m, mSize);

    // call mat2hsssym (t_mat2hsssym)
    GEN* res = t_mat2hsssym(A.data(), n*n, bt, m, mSize, "eps", 1.0e-10);
    if(!res){
        cerr<<"t_mat2hsssym returned NULL"<<endl;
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

    double eps = 1e-8; // numerical compression may introduce small errors
    bool ok = true;

    for(int i=0;i<N;i++){
        vector<int> ch = bt->GetChildren(i+1);
        if(ch.size() == 0){ // leaf -> expect D at res->D[i]
            int r0 = l[i].first;
            int r1 = l[i].second;
            int rows = r1 - r0 + 1;
            int cols = rows;

            if(res->dSizes[i].first != cols || res->dSizes[i].second != rows){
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
                    double expected = A[(r0 + rr)*n + (r0 + cc)];
                    double got = Dblock[cc + rr*cols];
                    if(std::abs(expected - got) > eps){
                        cerr<<fixed<<setprecision(12);
                        cerr<<"Mismatch D at node "<<i<<" row "<<rr<<" col "<<cc<<": expected "<<expected<<" got "<<got<<"\n";
                        ok = false; break;
                    }
                }
                if(!ok) break;
            }
            if(!ok) break;
        }
    }

    if(ok) cout<<"mat2hsssym diagonal-block check PASSED\n";
    else cout<<"mat2hsssym diagonal-block check FAILED\n";

    delete[] m;
    delete[] res;
    delete bt;
    return ok ? 0 : 1;
}
