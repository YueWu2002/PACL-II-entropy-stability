#pragma once
#include "pp/riemann_reference.hpp"

namespace pp
{
inline constexpr double blast_gamma=1.4;

inline State BlastInitial(double x)
{
   const double pressure=x<0.1?1000.:x>0.9?100.:0.01;
   return Conservative1D({1,0,pressure},blast_gamma);
}
}
