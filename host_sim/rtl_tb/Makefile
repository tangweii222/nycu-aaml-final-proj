SRC := ../../Platform/hw/srcs/NPU.v
obj_dir/VNPU: tb_npu.cpp $(SRC) ../npu_ref.h
	verilator --cc --exe --build -O3 -j 16 --top-module NPU -Wno-fatal -Wno-WIDTH \
	  --x-assign unique --x-initial unique $(SRC) tb_npu.cpp -CFLAGS "-O2 -std=c++17" -o VNPU >/dev/null
	@echo built obj_dir/VNPU
run: obj_dir/VNPU
	./obj_dir/VNPU 1 200
clean:
	rm -rf obj_dir
