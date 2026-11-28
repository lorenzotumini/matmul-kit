#pragma once
#include "experiment.h"

typedef enum { DIRECT, TILE, REGISTER_TILE, COMBINED_32, COMBINED_64, LIBRARY } Variant;
Variant combined_variant(Shape s);
