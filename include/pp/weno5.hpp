#pragma once
#include <cmath>

namespace pp
{
// Jiang--Shu FD-WENO5, left-biased reconstruction of a split flux.
inline double Weno5(double a,double b,double c,double d,double e)
{
   const double b0=13.0/12*std::pow(a-2*b+c,2)+0.25*std::pow(a-4*b+3*c,2);
   const double b1=13.0/12*std::pow(b-2*c+d,2)+0.25*std::pow(b-d,2);
   const double b2=13.0/12*std::pow(c-2*d+e,2)+0.25*std::pow(3*c-4*d+e,2);
   const double w0=0.1/std::pow(1e-6+b0,2),w1=0.6/std::pow(1e-6+b1,2),w2=0.3/std::pow(1e-6+b2,2);
   return (w0*(2*a-7*b+11*c)/6+w1*(-b+5*c+2*d)/6+w2*(2*c+5*d-e)/6)/(w0+w1+w2);
}
}
