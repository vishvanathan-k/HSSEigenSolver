# Prefer the system OpenBLAS/LAPACK install; fall back to the vendored copy.
ifneq ($(wildcard /usr/lib/x86_64-linux-gnu/libopenblas.so),)
	LDFLAGS += -lopenblas -llapacke -llapack -lblas
else ifneq ($(wildcard ../external/lib/libopenblas.so),)
	LDFLAGS += -L../external/lib -Wl,-rpath=../external/lib -lopenblas -llapacke -llapack -lblas
else
	LDFLAGS += -lopenblas -llapacke -llapack -lblas
endif

CXXFLAGS += -I../external/include 
CXXFLAGS += -DOPENBLAS
CXXFLAGS += -DDEBUG
GCC = g++
fmm: ../src/fmm1d_local_shift_2.cpp ../src/computeX_Scaled.cpp ../src/QR.cpp ../src/bsxfun.cpp testfmm.cpp
	$(GCC) $(CXXFLAGS) $^ -o $@ $(CFLAGS) $(LDFLAGS)

vhat: ../src/vhat.cpp testvhat.cpp
	$(GCC) $(CFLAGS) $^ -o $@

colnorms: ../src/bsxfun.cpp ../src/colnorms.cpp test_colnrm.cpp
		$(GCC)  $^ -o $@ $(CFLAGS)

rootf: ../src/bsxfun.cpp ../src/rootfinder.cpp testRootfinder.cpp
		$(GCC)  $^ -o $@ $(CFLAGS)

tb2hss: ../src/BinTree.cpp ../src/NPart.cpp ../src/band2hss.cpp testBand2hss.cpp
		$(GCC) $(CXXFLAGS) $^ -o $@ $(CFLAGS)

testsec: ../src/rootfinder.cpp ../src/bsxfun.cpp ../src/secular.cpp ../src/colnorms.cpp ../src/vhat.cpp testSEC.cpp
		$(GCC) $(CXXFLAGS) $^ -o $@ $(CFLAGS)

testsuperdcmv: ../src/superdcmv_cauchy.cpp ../src/cauchylikematvec.cpp ../src/bsxfun.cpp test_superdcmvs.cpp 
				$(GCC) $(CXXFLAGS) $^ -o $@ $(CFLAGS)

testm2: ../src/NPart.cpp ../src/BinTree.cpp ../src/test_mat2hsssym.cpp ../src/QR.cpp ../src/compr_new.cpp ../src/superdcmv_cauchy.cpp ../src/cauchylikematvec.cpp ../src/superDC.cpp ../src/bsxfun.cpp ../src/superdcmv_desc.cpp ../src/superdcmv_node.cpp ../src/secular.cpp ../src/colnorms.cpp ../src/vhat.cpp ../src/rootfinder.cpp ../src/divide2.cpp testmat2hss.cpp
			$(GCC) $(CXXFLAGS) $^ -o $@ $(CFLAGS)

validator: validator.cpp
	$(GCC) $(CXXFLAGS) $^ $(LDFLAGS) -o $@ $(CFLAGS) 

checkmat2hss: ../src/NPart.cpp ../src/BinTree.cpp ../src/test_mat2hsssym.cpp ../src/QR.cpp ../src/compr_new.cpp ../src/Generators.cpp ../src/band2hss.cpp check_mat2hss.cpp
			$(GCC) $(CXXFLAGS) $^ $(LDFLAGS) -o $@ $(CFLAGS)

checkband2hss: ../src/NPart.cpp ../src/BinTree.cpp ../src/band2hss.cpp check_band2hss.cpp
			$(GCC) $(CXXFLAGS) $^ $(LDFLAGS) -o $@ $(CFLAGS)

.PHONY: check_mat2hss check_band2hss
check_mat2hss: checkmat2hss
check_band2hss: checkband2hss

testmakeband: ../src/makeband.cpp testmakeband.cpp
			$(GCC) -DDEBUGINPUT $^ -o $@ $(CFLAGS)

testcauchylikematvec: ../src/cauchylikematvec.cpp ../src/bsxfun.cpp  test_cauchylikematvec.cpp
						g++ -DOPENBLAS -I../external/openblas/include -std=c++11  -O3 -o cauchylikematvec.o -c ../src/cauchylikematvec.cpp
						g++ -DOPENBLAS -I../external/openblas/include -std=c++11  -O3 -o test_cauchylikematvec.o -c test_cauchylikematvec.cpp
						$(GCC) -DOPENBLAS -I../external/openblas/include -std=c++11 -L../external/openblas/lib cauchylikematvec.o test_cauchylikematvec.o -lopenblas -o $@

test_superdcmv_cauchy: ../src/superdcmv_cauchy.cpp ../src/bsxfun.cpp ../src/cauchylikematvec.cpp test_superdcmv_cauchy.cpp
						g++ -DOPENBLAS -I../external/openblas/include -std=c++11  -g -o cauchylikematvec.o -c ../src/cauchylikematvec.cpp
						g++ -DOPENBLAS -I../external/openblas/include -std=c++11  -g -o test_superdcmv_cauchy.o -c test_superdcmv_cauchy.cpp
						g++ -DOPENBLAS -I../external/openblas/include -std=c++11  -g -o superdcmv_cauchy.o -c ../src/superdcmv_cauchy.cpp
						g++ -DOPENBLAS -I../external/openblas/include -std=c++11  -g -o bsxfun.o -c ../src/bsxfun.cpp
						$(GCC) -DOPENBLAS -I../external/openblas/include -std=c++11 -L../external/openblas/lib cauchylikematvec.o bsxfun.o test_superdcmv_cauchy.o superdcmv_cauchy.o -lopenblas -o $@
clean:
	rm -rf fmm
	rm -rf vhat
	rm -rf colnorms
	rm -rf rootf
	rm -rf tb2hss
	rm -rf validator
	rm -rf testm2
	rm -rf checkband2hss
	rm -rf checkmat2hss
	rm -rf testmakeband
	rm -rf testcauchylikematvec
	rm -rf test_superdcmv_cauchy
	rm *.o
