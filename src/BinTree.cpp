#include<math.h>
#include<assert.h>
#include"BinTree.h"
#include <unordered_map>

//This function creates a perfect binary tree with n nodes.
//IDEA: We can make it faster by making a vector of size n once and then accessing index.
vector<int> btree(int n){
    
    if(n%2 == 0){
        cout<<"Error!! cannot create the tree input must be odd";
        assert(false);
    }

    if(n > 3){
        int m = (n-1)/2;
        vector<int> t11 = btree(m);
        vector<int> t22 = t11;

        for(int i = 0; i < t22.size(); i++)
            t22[i] = t22[i] + m;

        t11[t11.size() - 1] = n;
        t22[t22.size() - 1] = n;
        
        vector<int> result;
        result.reserve(t11.size() + t22.size() + 1);  
        result.insert(result.end(), t11.begin(), t11.end());
        result.insert(result.end(), t22.begin(), t22.end()); 
        result.push_back(0);

        return result;
    }

    else if (n == 3){
        vector<int> result = {3, 3, 0};
        return result;
    }
    
    else{
        vector<int> result = {0};
        return result;
    }

}



//This function creates a full binary tree with n nodes.
vector<int> ntree(int n){
    
    if(n%2 == 0){
        cout<<"Error!! cannot create the tree input must be odd";
        assert(false);
    }

    if(n == 1){
        vector<int> result = {0};
        return result;
    }    

    else{
        //n is always positive. so we can use integer compiler instrinics. count leading zeroes to do this job.
        int n1 = floor(log2(n));
        n1 = pow(2, n1) - 1;

        // int n1 = (1<<(31 - __builtin_clz(n))) - 1;

        vector<int>tr1 = btree(n1); 

        vector<int>tr2 = ntree(n-n1-1);
        for(int i = 0; i < tr2.size(); i++)
            tr2[i] = tr2[i] + n1;
        
        tr1[tr1.size() - 1] = n;
        tr2[tr2.size() - 1] = n;      


        vector<int> result;
        result.reserve(tr1.size() + tr2.size() + 1);
        result.insert(result.end(), tr1.begin(), tr1.end());
        result.insert(result.end(), tr2.begin(), tr2.end());
        result.push_back(0);
        return result;
    }
}



//This function creates full binary tree with nodes n.
void BinTree::Create(int n){
    
    if(n%2 == 0){
        cout<<"Error!! cannot create the tree input must be odd";
        assert(false);
    }

    numNodes = n;
    // cout<<"Creating tree with "<<n<<" nodes";

    tr = ntree(n);
    for(int i = 0; i < numNodes; i++){
        if(tr[i] == 0) continue;
        ch[tr[i]].push_back(i+1);    
    }

    nodeAtLvl = hsslevel();
    //ntree(int n);
    
}



//This function returns the childrens of a node. 
vector<int> BinTree::GetChildren(int ID)
{
	vector<int> ret;
    unordered_map<int , vector<int>>::iterator it;
    it = ch.find(ID);
    if(it != ch.end())
        ret = it->second;
	return ret;
}



//This function returns the smallest descendents of all the nodes.
vector<int> BinTree::GetTreeDesc(){
    vector<int> result(numNodes+1);

    for(int i = 1; i <= numNodes; i++){
        if(GetChildren(i).size() == 0){
            result[i] = i;
        }
        else{
            result[i] = result[GetChildren(i)[0]];
        }
    }

    return result;
}



// This function returns number of nodes in the tree.
int BinTree::GetNumNodes(){
    return numNodes;
}



//This function returns all the nodes stored in level order.
vector<vector<int>> BinTree::hsslevel(){
    
    vector<vector<int>>nodes_lvl;
    
    vector<int> curr;
    curr.push_back(numNodes);
    
    while(!curr.empty())
    {        
        nodes_lvl.push_back(curr);

        vector<int>nextlvl;
        for(int j = 0; j < curr.size(); j++){
            vector<int>ch = GetChildren(curr[j]);
            if(!ch.empty()){
                nextlvl.insert(nextlvl.end(), ch.begin(), ch.end());
            }
            else{
                leaves.push_back(curr[j]);
            }
        }

        curr = move(nextlvl);
    }  
    numLevels = nodes_lvl.size();
    return nodes_lvl;
}
