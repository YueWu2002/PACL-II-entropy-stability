#pragma once
#include "pp/spatial.hpp"
#include "pp/scalar.hpp"
namespace pp
{
inline double EvaluateScalar(const Coefficients &u,const mfem::Vector &shape)
{
   if(u.size()!=std::size_t(shape.Size())) throw std::invalid_argument("scalar coefficient layout mismatch");
   double result=0;
   for(int i=0;i<shape.Size();++i) result+=u[i]*shape[i];
   return result;
}
// A P2 segment attains its extrema at an endpoint or its sole interior
// stationary point. Work in reference coordinates; never alter the cell mean.
template <typename Evaluate,typename Inspect>
inline void InspectP2Extrema(const mfem::FiniteElement &fe,Evaluate evaluate,Inspect inspect)
{
   if(fe.GetGeomType()!=mfem::Geometry::SEGMENT||fe.GetOrder()!=2) return;
   mfem::Vector shape(fe.GetDof());mfem::IntegrationPoint ip;
   auto value=[&](double x)
   {ip.Set1(x);fe.CalcShape(ip,shape);return evaluate(shape);};
   const auto left=value(0);inspect(shape);
   const auto right=value(1);inspect(shape);
   const auto middle=value(0.5);
   const auto a=2*((right-middle)+(left-middle));
   const auto b=right-left-a;
   if(a!=0)
   {
      const double x=-b/(2*a);
      if(x>0&&x<1) {value(x);inspect(shape);}
   }
}
template <typename Inspect>
inline void InspectScalarP2Extrema(const mfem::FiniteElement &fe,const Coefficients &u,Inspect inspect)
{
   InspectP2Extrema(fe,[&](const mfem::Vector &shape){return EvaluateScalar(u,shape);},inspect);
}
class ScalarCellOperator
{
   const CellData &cell;
   std::vector<FacePoint> boundary;
   mfem::DenseMatrix inverse_mass;
   ScalarLaw law;
public:
   ScalarCellOperator(const CellData &data,std::vector<FacePoint> faces,ScalarLaw flux)
      :cell(data),boundary(std::move(faces)),inverse_mass(data.mass.Height()),law(std::move(flux))
   {
      mfem::DenseMatrixInverse inverse(data.mass); inverse.GetInverseMatrix(inverse_mass);
   }
   void ValidateFinite(const Coefficients &u) const
   {
      auto check=[&](const mfem::Vector &shape)
      {if(!std::isfinite(EvaluateScalar(u,shape))) throw std::domain_error("nonfinite scalar predictor");};
      for(const auto &q:cell.points) check(q.shape);
      for(const auto &q:boundary) check(q.shape);
   }

   Coefficients Volume(const Coefficients &u) const
   {
      const int nd=cell.mass.Height(); Coefficients load(nd,0);
      for(const auto &point:cell.points)
      {
         const double value=EvaluateScalar(u,point.shape);
         const auto fx=law.normal_flux(value,{1,0}),fy=law.normal_flux(value,{0,1});
         for(int i=0;i<nd;++i)
            load[i]+=point.weight*(fx*point.gradient(i,0)+(point.gradient.Width()>1?fy*point.gradient(i,1):0));
      }
      return load;
   }
   Coefficients ApplyInverseMass(const Coefficients &load) const
   {
      const int nd=cell.mass.Height(); CheckResidual(load,nd);
      Coefficients result(nd,0);
      for(int i=0;i<nd;++i) for(int j=0;j<nd;++j)
         result[i]+=inverse_mass(i,j)*load[j];
      return result;
   }
   Coefficients Local(const Coefficients &u) const
   {
      auto load=Volume(u); const int nd=cell.mass.Height();
      for(const auto &point:boundary)
      {
         const auto flux=law.normal_flux(EvaluateScalar(u,point.shape),point.normal);
         for(int i=0;i<nd;++i)
            load[i]-=point.weight*flux*point.shape[i];
      }
      return ApplyInverseMass(load);
   }
};

inline void AddScalarFaceLoad(Coefficients &load,const mfem::Vector &shape,
                              double flux,double weight,double orientation)
{
   for(int i=0;i<shape.Size();++i) load[i]-=orientation*weight*shape[i]*flux;
}
}
