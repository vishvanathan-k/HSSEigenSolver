#pragma once
#include "eigenmatrix.h"
class SECU
{
    public:
        nonleaf *Q;
        double  *Lam;
        double percent;
};

SECU *secular(double *d, int dSize, double *v, int vSize,double N = 17000);