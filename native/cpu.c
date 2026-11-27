#include "cpu.h"

int main(void) {
    const Method methods[] = {{"dot", dot_product}, {"rows", row_sweep}, {"threads", four_workers}};
    run_experiments("CPU", methods, sizeof methods / sizeof methods[0]);
    return 0;
}
