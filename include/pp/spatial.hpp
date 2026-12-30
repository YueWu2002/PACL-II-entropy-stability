#pragma once
#include "pp/cell.hpp"
#include "pp/euler.hpp"
#include "pp/predictor.hpp"
#include <sstream>
#include <iomanip>

namespace pp
{
using CellFilter=std::function<void(std::vector<Coefficients> &,const std::vector<Coefficients> &)>;
// Component-major layout: coefficient(component*ndof + local_dof).
inline State Evaluate(const Coefficients &u,const mfem::Vector &shape)
{
   const int nd=shape.Size();
   if(u.size()!=static_cast<std::size_t>(4*nd)) throw std::invalid_argument("Euler coefficient layout mismatch");
   State value{};
   for(int c=0;c<4;++c) for(int i=0;i<nd;++i) value[c]+=u[c*nd+i]*shape[i];
   return value;
}
struct FacePoint
{
   double weight;
   Normal normal;
   mfem::Vector shape;
};
// Straight reference-cell edges mapped through the same physical geometry.
inline std::vector<FacePoint> CellBoundary(const mfem::FiniteElement &fe,
                                           mfem::ElementTransformation &map,int p)
{
   const auto geom=fe.GetGeomType();
   if(geom==mfem::Geometry::SEGMENT)
   {
      std::vector<FacePoint> boundary;
      for(int side=0;side<2;++side)
      {
         mfem::IntegrationPoint ip;ip.Set1(side);
         FacePoint point;point.weight=1;point.normal={side?1.0:-1.0,0};
         point.shape.SetSize(fe.GetDof());fe.CalcShape(ip,point.shape);
         boundary.push_back(std::move(point));
      }
      return boundary;
   }
   std::vector<std::array<double,2>> vertices;
   if(geom==mfem::Geometry::TRIANGLE) vertices={{0,0},{1,0},{0,1}};
   else if(geom==mfem::Geometry::SQUARE) vertices={{0,0},{1,0},{1,1},{0,1}};
   else throw std::invalid_argument("2D cell boundary required");
   mfem::IntegrationRule line;
   mfem::QuadratureFunctions1D::GaussLegendre(p+1,&line);
   std::vector<FacePoint> boundary;
   for(std::size_t e=0;e<vertices.size();++e)
   {
      const auto a=vertices[e],b=vertices[(e+1)%vertices.size()];
      for(int q=0;q<line.GetNPoints();++q)
      {
         const double s=line.IntPoint(q).x;
         mfem::IntegrationPoint ip;
         ip.Set2((1-s)*a[0]+s*b[0],(1-s)*a[1]+s*b[1]); map.SetIntPoint(&ip);
         const auto &jac=map.Jacobian();
         const double tx=jac(0,0)*(b[0]-a[0])+jac(0,1)*(b[1]-a[1]);
         const double ty=jac(1,0)*(b[0]-a[0])+jac(1,1)*(b[1]-a[1]);
         const double length=std::hypot(tx,ty);
         if(!(length>0)) throw std::domain_error("degenerate edge");
         FacePoint node; node.weight=line.IntPoint(q).weight*length;
         node.normal={ty/length,-tx/length}; node.shape.SetSize(fe.GetDof());
         fe.CalcShape(ip,node.shape); boundary.push_back(std::move(node));
      }
   }
   map.SetIntPoint(nullptr);
   return boundary;
}
inline double MaxSampledSpeed(const Coefficients &u,const CellData &cell,
                              const std::vector<FacePoint> &boundary,double gamma)
{
   double speed=0;
   auto inspect=[&](const mfem::Vector &shape)
   {
      const auto value=Evaluate(u,shape);
      if(!Admissible(value)) throw std::domain_error("inadmissible accepted state in CFL sampling");
      const double a=std::hypot(value[1],value[2])/value[0]+
         std::sqrt(gamma*(gamma-1)*InternalEnergy(value)/value[0]);
      if(!std::isfinite(a)) throw std::domain_error("nonfinite sampled CFL speed");
      speed=std::max(speed,a);
   };
   for(const auto &q:cell.points) inspect(q.shape);
   for(const auto &q:boundary) inspect(q.shape);
   return speed;
}
class EulerCellOperator
{
   const CellData &cell;
   std::vector<FacePoint> boundary;
   mfem::DenseMatrix inverse_mass;
   double gamma;
public:
   EulerCellOperator(const CellData &data,std::vector<FacePoint> faces,double gas_gamma)
      :cell(data),boundary(std::move(faces)),inverse_mass(data.mass.Height()),gamma(gas_gamma)
   {
      mfem::DenseMatrixInverse inverse(data.mass); inverse.GetInverseMatrix(inverse_mass);
   }
   void ValidateDensity(const Coefficients &u) const
   {
      auto check=[&](const mfem::Vector &shape,const char *kind,int index)
      {
         const auto state=Evaluate(u,shape);
         if(!Finite(state)||!(state[0]>0))
         {
            std::ostringstream message;
            message<<std::setprecision(17)
                   <<(Finite(state)?"nonpositive predictor density":"nonfinite predictor state")
                   <<", point_type="<<kind<<", point_index="<<index
                   <<", rho="<<state[0]<<", mx="<<state[1]<<", my="<<state[2]<<", E="<<state[3];
            throw std::domain_error(message.str());
         }
      };
      for(std::size_t q=0;q<cell.points.size();++q) check(cell.points[q].shape,"volume",q);
      for(std::size_t q=0;q<boundary.size();++q) check(boundary[q].shape,"face",q);
   }

   Coefficients Volume(const Coefficients &u) const
   {
      const int nd=cell.mass.Height(); Coefficients load(4*nd,0);
      for(const auto &point:cell.points)
      {
         const State value=Evaluate(u,point.shape);
         const auto fx=EulerFlux(value,{1,0},gamma),fy=EulerFlux(value,{0,1},gamma);
         for(int c=0;c<4;++c) for(int i=0;i<nd;++i)
            load[c*nd+i]+=point.weight*(fx[c]*point.gradient(i,0)+(point.gradient.Width()>1?fy[c]*point.gradient(i,1):0));
      }
      return load;
   }
   Coefficients ApplyInverseMass(const Coefficients &load) const
   {
      const int nd=cell.mass.Height(); CheckResidual(load,4*nd);
      Coefficients result(4*nd,0);
      for(int c=0;c<4;++c) for(int i=0;i<nd;++i) for(int j=0;j<nd;++j)
         result[c*nd+i]+=inverse_mass(i,j)*load[c*nd+j];
      return result;
   }
   Coefficients Local(const Coefficients &u) const
   {
      auto load=Volume(u); const int nd=cell.mass.Height();
      for(const auto &point:boundary)
      {
         const auto flux=EulerFlux(Evaluate(u,point.shape),point.normal,gamma);
         for(int c=0;c<4;++c) for(int i=0;i<nd;++i)
            load[c*nd+i]-=point.weight*flux[c]*point.shape[i];
      }
      return ApplyInverseMass(load);
   }
};
// Feed one shared HLL value to this operation on each side, with signs +/-1.
inline void AddFaceLoad(Coefficients &load,const mfem::Vector &shape,
                       const State &flux,double weight,double orientation)
{
   const int nd=shape.Size();
   if(load.size()!=static_cast<std::size_t>(4*nd)) throw std::invalid_argument("face load size mismatch");
   for(int c=0;c<4;++c) for(int i=0;i<nd;++i)
      load[c*nd+i]-=orientation*weight*shape[i]*flux[c];
}
}
