#include "strumpack_adapter.hpp"

#ifdef USE_STRUMPACK_SYEV

namespace strumpack { namespace blas {
  int syev(char jobz, char uplo, int n, double* a, int lda, double* w);
} }

int sp_syev_rowmajor(char jobz, char uplo, int n,
                     const double* a_row, int lda,
                     std::vector<double>& w,
                     double* z_row, int ldz) {
  if (n <= 0) { w.clear(); return 0; }
  if (!a_row || lda < n) return -1;
  // Pack row-major A into column-major buffer (n x n)
  std::vector<double> Acol(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      Acol[static_cast<std::size_t>(j) * n + i] = a_row[static_cast<std::size_t>(i) * lda + j];

  w.resize(n);
  // Call STRUMPACK BLAS/LAPACK wrapper (in-place on Acol)
  int info = strumpack::blas::syev(jobz, uplo, n, Acol.data(), n, w.data());
  if (info != 0) return info;

  if (jobz == 'V' || jobz == 'v') {
    if (!z_row || ldz < n) return -2;
    // Fill row-major eigenvectors from column-major Acol
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        z_row[static_cast<std::size_t>(i) * ldz + j] = Acol[static_cast<std::size_t>(j) * n + i];
  }
  return 0;
}

#else

// Stub when STRUMPACK integration is disabled
int sp_syev_rowmajor(char, char, int,
                     const double*, int,
                     std::vector<double>&,
                     double*, int) {
  return -999; // not enabled
}

#endif
