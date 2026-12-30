#pragma once
#include "pp/spatial.hpp"
namespace pp
{
// Dedicated vector DG space exchanges only face-neighbour coefficients.
class EulerFaceExchange
{
   mfem::ParFiniteElementSpace space;
   mfem::ParGridFunction field;
public:
   EulerFaceExchange(mfem::ParMesh &mesh,const mfem::FiniteElementCollection &fec)
      :space(&mesh,&fec,4,mfem::Ordering::byNODES),field(&space) {}
   void Update(const std::vector<Coefficients> &owned)
   {
      int valid=owned.size()==std::size_t(space.GetNE()),global=0;
      if(valid) for(int e=0;e<space.GetNE();++e)
      {
         if(owned[e].size()!=std::size_t(4*space.GetFE(e)->GetDof())) valid=0;
         for(double x:owned[e]) if(!std::isfinite(x)) valid=0;
      }
      MPI_Allreduce(&valid,&global,1,MPI_INT,MPI_MIN,space.GetComm());
      if(!global) throw std::domain_error("invalid Euler face-exchange input");
      for(int e=0;e<space.GetNE();++e)
      {
         mfem::Array<int> dofs;space.GetElementVDofs(e,dofs);
         mfem::Vector values(dofs.Size());
         for(int i=0;i<dofs.Size();++i) values[i]=owned[e][i];
         field.SetSubVector(dofs,values);
      }
      field.ExchangeFaceNbrData();
   }
   Coefficients NeighbourCoefficients(int neighbour) const
   {
      mfem::Array<int> dofs;space.GetFaceNbrElementVDofs(neighbour,dofs);
      mfem::Vector values;field.FaceNbrData().GetSubVector(dofs,values);
      Coefficients u(values.Size());
      for(int i=0;i<values.Size();++i) u[i]=values[i];
      return u;
   }
   State Neighbour(int neighbour,const mfem::IntegrationPoint &point) const
   {
      const auto &fe=*space.GetFaceNbrFE(neighbour);
      mfem::Vector shape(fe.GetDof());fe.CalcShape(point,shape);
      return Evaluate(NeighbourCoefficients(neighbour),shape);
   }
};
}
