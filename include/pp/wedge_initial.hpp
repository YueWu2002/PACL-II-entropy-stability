#pragma once
#include "pp/euler.hpp"
namespace pp
{
inline State WedgeInitialState(double x,double y,double shock_x,bool diffraction120,
                              const State &upstream,const State &downstream)
{
   // Example6.9: the initial shock is confined to the upper channel y>=6.
   // The lower fluid behind the corner starts as undisturbed ambient gas.
   return x<shock_x&&(!diffraction120||y>=6)?downstream:upstream;
}
}
