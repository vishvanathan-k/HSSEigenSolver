OPENBLAS_ROOT ?= ./external/openblas

# Prefer the system OpenBLAS/LAPACK installation. OpenBLAS also provides the
# cblas API, so a separate -lcblas is not required in the normal case.
ifneq ($(wildcard /usr/lib/x86_64-linux-gnu/libopenblas.so),)
	OPENBLAS_ROOT := /usr/lib/x86_64-linux-gnu
endif

ifeq ($(OPENBLAS), 1)
	CXXFLAGS += -DOPENBLAS
	ifneq ($(strip $(OPENBLAS_ROOT)),)
		CXXFLAGS += -I$(OPENBLAS_ROOT)/include
		ifneq ($(wildcard $(OPENBLAS_ROOT)/lib/libopenblas.so),)
			LDFLAGS += -L$(OPENBLAS_ROOT)/lib
		endif
	endif
	LDFLAGS += -lopenblas -llapacke
	CC=g++
else
# 	CC=icpx
# 	LDFLAGS = -lmkccl_rt
	ifneq ($(wildcard /usr/lib/x86_64-linux-gnu/libopenblas.so),)
		LDFLAGS = -lopenblas -llapacke
	else ifneq ($(wildcard $(OPENBLAS_ROOT)/lib/libopenblas.so),)
		LDFLAGS = -L$(OPENBLAS_ROOT)/lib -Wl,-rpath=$(OPENBLAS_ROOT)/lib -lopenblas -llapacke
	else
		LDFLAGS = -lblas -lcblas -llapack -llapacke
	endif
	CC=g++
endif

# enable CUDA/cuBLAS acceleration
ifeq ($(CUDA), 1)
	CUDA_HOME ?= /usr/local/cuda
	CXXFLAGS += -DUSE_CUBLAS -I$(CUDA_HOME)/include
	CXXFLAGS += -DUSE_CUSOLVER
# LDFLAGS += -L$(CUDA_HOME)/lib64 -lcublas -lcudart -lcusolver
	LDFLAGS += -L$(CUDA_HOME)/lib64 -lcusolver -lcublas -lcublasLt -lcudart -pthread -ldl -lrt 
endif

# enable ROCm/hipBLAS acceleration
ifeq ($(ROCM), 1)
	ROCM_PATH ?= /opt/rocm-7.2.1
	CXXFLAGS += -DUSE_HIPBLAS -I$(ROCM_PATH)/include -I$(ROCM_PATH)/include/hipblas
	CXXFLAGS += -DUSE_HIPSOLVER -I$(ROCM_PATH)/include -I$(ROCM_PATH)/include/hipsolver
	LDFLAGS += -L$(ROCM_PATH)/lib -lhipblas -lhipsolver
	CC = hipcc
	CXXFLAGS += --offload-arch=gfx90a
endif

# enable STRUMPACK syev
ifeq ($(STRUMPACK), 1)
	# Set STRUMPACK_HOME to the installation prefix
	STRUMPACK_HOME ?= ../strum/STRUMPACK-8.0.0/install
	CXXFLAGS += -DUSE_STRUMPACK_SYEV -I$(STRUMPACK_HOME)/include
	# put libstrumpack before BLAS/LAPACK for static linkers; shared works either way
	LDFLAGS := -L$(STRUMPACK_HOME)/lib -lstrumpack $(LDFLAGS)
endif

# Compiler settings - Can be customized.
CXXFLAGS += -std=c++11 
ifeq ($(PARALLEL),1)
	CXXFLAGS += -fopenmp -DPARALLEL
endif

ifeq ($(TASK),1)
	CXXFLAGS += -fopenmp -DPARALLEL_TASK
endif

ifeq ($(CILK),1)
	CC = clang++
	CXXFLAGS += -fopencilk -DOPEN_CILK
endif
#LDFLAGS+= -fopencilk
#CXXFLAGS += -DMKL_ILP64
ifeq ($(PERF),1)
	# Keep optimized code while preserving call stacks for perf.
	CXXFLAGS += -O3 -g -fno-omit-frame-pointer -fno-optimize-sibling-calls
else ifeq ($(DEBUG),1)
	CXXFLAGS += -g -DDEBUG
else
	CXXFLAGS += -O3
endif

ifeq ($(DIST), 1)
	CC = mpic++
	CXXFLAGS += -DDIST
endif

ifeq ($(HYBRD), 1)
	CC = mpic++
	CXXFLAGS += -DHYBRD -fopenmp
endif

# Makefile settings - Can be customized.
APPNAME = Test
EXT = .cpp
SRCDIR = src
OBJDIR = obj

MIXED_MODE ?= 1
CXXFLAGS += -DMIXED_MODE=$(MIXED_MODE)

SRC = $(wildcard $(SRCDIR)/*$(EXT))
OBJ = $(SRC:$(SRCDIR)/%$(EXT)=$(OBJDIR)/%.o)

ifeq ($(CUDA), 1)
	CUSRC = $(wildcard $(SRCDIR)/*.cu)
	OBJ += $(CUSRC:$(SRCDIR)/%.cu=$(OBJDIR)/%.o)
endif


.PHONY: all
all: objdir $(APPNAME)

# Builds the app
$(APPNAME): $(OBJ)
	$(CC) $(CXXFLAGS) $^ $(LDFLAGS) -o Test	

# Creates the dependecy rules
#%.d: $(SRCDIR)/%$(EXT)
#	@$(CPP) $(CFLAGS) $< -MM -MT $(@:%.d=$(OBJDIR)/%.o) >$@

# Includes all .h files
#-include $(DEP) 

.PHONY: objdir
objdir:
	mkdir -p obj/

# Building rule for .o files and its .c/.cpp in combination with all .h
$(OBJDIR)/%.o: $(SRCDIR)/%$(EXT)
	$(CC) $(CXXFLAGS) -o $@ -c $<

$(OBJDIR)/%.o: $(SRCDIR)/%.cu
	/usr/local/cuda-12.6/bin/nvcc -O3 -std=c++11 -I$(CUDA_HOME)/include -c $< -o $@

# Cleans complete project
.PHONY: clean
clean:
	rm -rf $(OBJ) $(DEP) $(APPNAME)

# Cleans only all files with the extension .d
.PHONY: cleandep
cleandep:
	rm $(DEP)

CILKBENCH = Testbench
CILKSCALE = Testscale

objbench:
	rm -rf obj/bench/
	mkdir -p obj/bench/

objscale:
	rm -rf obj/scale/
	mkdir -p obj/scale/

BENCHAPP = Testbench

OBJBench = $(SRC:$(SRCDIR)/%$(EXT)=$(OBJDIR)/bench/%.o)

$(OBJDIR)/bench/%.o: $(SRCDIR)/%$(EXT)
	clang++ $(CXXFLAGS) -fopencilk -DOPEN_CILK -fcilktool=cilkscale-benchmark -o $@ -c $<

$(BENCHAPP): $(OBJBench)
	clang++ $(CXXFLAGS) -fopencilk -DOPEN_CILK -fcilktool=cilkscale-benchmark $^ $(LDFLAGS) -o Testbench

Benchmark: objbench $(BENCHAPP)

SCALEAPP = Testscale

OBJScale = $(SRC:$(SRCDIR)/%$(EXT)=$(OBJDIR)/scale/%.o)

$(OBJDIR)/scale/%.o: $(SRCDIR)/%$(EXT)
	clang++ $(CXXFLAGS) -fopencilk -DOPEN_CILK -fcilktool=cilkscale -o $@ -c $<

$(SCALEAPP): $(OBJScale)
	clang++ $(CXXFLAGS) -fopencilk -DOPEN_CILK -fcilktool=cilkscale $^ $(LDFLAGS) -o Testscale

Scale: objscale $(SCALEAPP)

runSortScale: # Scale Benchmark
	python3 /home/sysad/customsoftware/opencilk_2_0_0/share/Cilkscale_vis/cilkscale.py -c ./Testscale -b ./Testbench -cpus 1,2,3,4,8,16,32,48  --output-csv report.csv --output-plot report.pdf --args ../hssdata/triad_8k.txt 65536 64 2 1 96 10