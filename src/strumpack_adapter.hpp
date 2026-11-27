#pragma once

#include <vector>

int sp_syev_rowmajor(char jobz, char uplo, int n,
                     const double* a_row, int lda,
                     std::vector<double>& w,
                     double* z_row, int ldz);

