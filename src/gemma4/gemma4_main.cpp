// src/gemma4/gemma4_main.cpp - strata-gemma4: the Gemma 4 engine path on its own (the same entry point `strata` switches
// to for a gemma4 model).
#include "strata/gemma4/engine.hpp"

int main(int argc, char** argv) { return strata::gemma4::run(argc, argv); }
