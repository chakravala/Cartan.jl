module MakieExt

#   This file is part of Cartan.jl
#   It is licensed under the GPL license
#   Cartan Copyright (C) 2023 Michael Reed
#       _           _                         _
#      | |         | |                       | |
#   ___| |__   __ _| | ___ __ __ ___   ____ _| | __ _
#  / __| '_ \ / _` | |/ / '__/ _` \ \ / / _` | |/ _` |
# | (__| | | | (_| |   <| | | (_| |\ V / (_| | | (_| |
#  \___|_| |_|\__,_|_|\_\_|  \__,_| \_/ \__,_|_|\__,_|
#
#   https://github.com/chakravala
#   https://crucialflow.com

using Grassmann, Cartan
isdefined(Cartan, :Requires) ? (import Cartan: Makie) : (using Makie)

import Cartan: linegraph, linegraph!
funsym(sym) = String(sym)[end] == '!' ? sym : Symbol(sym,:!)

import Cartan: polytransform, unorientedpoly, orientedpoly
import Cartan: argarrows, argarrows2, argarrows3, gridargs
import Cartan: tangentbundle, tangentbundle!, normalbundle, normalbundle!
import Cartan: planesbundle, planesbundle!, spacesbundle, spacesbundle!
import Cartan: arrowsbundle, arrowsbundle!, scaledarrows, scaledarrows!
import Cartan: scaledfield, scaledfield!, scaledbundle, scaledbundle!
import Cartan: scaledplanes, scaledplanes!, scaledspaces, scaledspaces!
import Cartan: planes, planes!, spaces, spaces!, linegraph, graylines, graylines!
import Cartan: Limit

function Cartan.graylines(x,lw::Int=3;args...)
    fig = Makie.lines(x;colormap=:grays,linewidth=lw,args...)
    Makie.lines!(x;color=:black,linestyle=:dash,args...)
    return fig
end
function Cartan.graylines!(x,lw::Int=3;args...)
    Makie.lines!(x;colormap=:grays,linewidth=lw,args...)
    Makie.lines!(x;color=:black,linestyle=:dash,args...)
end
function Cartan.graylines(x,f::Function,lw::Int=3;args...)
    fig = Makie.lines(x,f;colormap=:grays,linewidth=lw,args...)
    Makie.lines!(x,f;color=:black,linestyle=:dash,args...)
    return fig
end
function Cartan.graylines!(x,f::Function,lw::Int=3;args...)
    Makie.lines!(x,f;colormap=:grays,linewidth=lw,args...)
    Makie.lines!(x,f;color=:black,linestyle=:dash,args...)
end
function Cartan.graylines(x,f::TensorField,lw::Int=3;args...)
    fig = Makie.lines(x,f;colormap=:grays,linewidth=lw,args...)
    Makie.lines!(x,f;color=:black,linestyle=:dash,args...)
    return fig
end
function Cartan.graylines!(x,f::TensorField,lw::Int=3;args...)
    Makie.lines!(x,f;colormap=:grays,linewidth=lw,args...)
    Makie.lines!(x,f;color=:black,linestyle=:dash,args...)
end

for (mod,funlist) ∈ ((:Cartan,()),
        (:Makie,(:lines,)))
    for fun ∈ funlist
        @eval begin
        end
    end
end

Makie.lines(t::TensorField{B,F,2} where {B,F};args...) = Makie.lines(Variation(t);args...)
Makie.lines!(t::TensorField{B,F,2} where {B,F};args...) = Makie.lines!(Variation(t);args...)
Makie.lines(t::TensorField{B,F,2} where {B,F},f;args...) = Makie.lines(Variation(t),f;args...)
Makie.lines!(t::TensorField{B,F,2} where {B,F},f;args...) = Makie.lines!(Variation(t),f;args...)

for (mod,funlist) ∈ ((:Cartan,(:linegraph,:scaledarrows,:planes,:scaledplanes,:spaces,:scaledspaces,:scaledfield,:scaledbundle,:arrowsbundle,:planesbundle,:spacesbundle,:tangentbundle,:normalbundle)),
        (:Makie,(:wireframe,:mesh,:lines,:linesegments,:streamplot,:volume,:contour,:contourf,:contour3d,:heatmap,:voxels,:volumeslices,:surface,:scatter,:text,:arrows,:arrows2d,:arrows3d)))
    for fun ∈ funlist
        @eval begin
            $mod.$fun(t::TensorField{B,<:TensorField} where B;args...) = $mod.$fun(vec(fiber(t));args...)
            $mod.$fun(t::TensorField{B,<:TensorField,1} where B;args...) = $mod.$fun(fiber(t);args...)
            function $mod.$fun(t::Components;args...)
                out = Makie.$fun(t[1];args...)
                display(out)
                for i ∈ 2:length(t)
                    Makie.$(Symbol(fun,:!))(t[i];args...)
                end
                return out
            end
            function $mod.$(Symbol(fun,:!))(t::Components;args...)
                Makie.$(Symbol(fun,:!))(t[1];args...)
                for i ∈ 2:length(t)
                    Makie.$(Symbol(fun,:!))(t[i];args...)
                end
            end
            $mod.$fun(t::Limit;args...) = Makie.$fun(last(t);args...)
            $mod.$(Symbol(fun,:!))(t::Limit;args...) = Makie.$(Symbol(fun,:!))(last(t);args...)
            $mod.$fun(t::LocalTensor;args...) = Makie.$fun(fiber(t);args...)
            $mod.$(Symbol(fun,:!))(t::LocalTensor;args...) = Makie.$(Symbol(fun,:!))(fiber(t);args...)
        end
    end
end
for fun ∈ (:mesh,:lines)
    @eval begin
        function Makie.$fun(t::Components,f;args...)
            out = Makie.$fun(t[1],f;args...)
            display(out)
            for i ∈ 2:length(t)
                Makie.$(Symbol(fun,:!))(t[i],f;args...)
            end
            return out
        end
        function Makie.$(Symbol(fun,:!))(t::Components,f;args...)
            Makie.$(Symbol(fun,:!))(t[1],f;args...)
            for i ∈ 2:length(t)
                Makie.$(Symbol(fun,:!))(t[i],f;args...)
            end
        end
        Makie.$fun(t::Limit,f;args...) = Makie.$fun(last(t);args...)
        Makie.$(Symbol(fun,:!))(t::Limit,f;args...) = Makie.$(Symbol(fun,:!))(last(t);args...)
        Makie.$fun(t::LocalTensor,f;args...) = Makie.$fun(fiber(t);args...)
        Makie.$(Symbol(fun,:!))(t::LocalTensor,f;args...) = Makie.$(Symbol(fun,:!))(fiber(t);args...)
    end
end
Makie.convert_arguments(P::Type{<:Makie.Scatter},t::TensorField{B,<:AbstractComplex} where B) = Makie.convert_arguments(P,vectorize(t))
Makie.convert_arguments(P::Type{<:Makie.Wireframe},t::TensorField{B,<:AbstractComplex} where B) = Makie.convert_arguments(P,vectorize(t))
Makie.convert_arguments(P::Type{<:Makie.Arrows2D},t::TensorField{B,<:AbstractComplex} where B) = Makie.convert_arguments(P,vectorize(t))
Makie.convert_arguments(P::Type{<:Makie.Arrows3D},t::TensorField{B,<:AbstractComplex} where B) = Makie.convert_arguments(P,vectorize(t))
Makie.convert_arguments(P::Type{<:Makie.Mesh},t::TensorField{B,<:AbstractComplex,2} where B) = Makie.convert_arguments(P,vectorize(t))
Makie.convert_arguments(P::Type{<:Makie.StreamPlot},t::TensorField{B,<:AbstractComplex,2} where B) = Makie.convert_arguments(P,vectorize(t))
for fun ∈ (:scaledarrows,:scaledarrows!,:linegraph,:linegraph!)
    @eval $fun(t::TensorField{B,<:AbstractComplex} where B,args...;kw...) = $fun(vectorize(t),args...;kw...)
end
for fun ∈ (:(Makie.arrows),:(Makie.arrows!),:(Makie.arrows2d),:(Makie.arrows2d!),:scaledarrows,:scaledarrows!,:linegraph,:linegraph!)
    @eval $fun(M::TensorField{B,<:AbstractComplex} where B,t::TensorField{B,<:AbstractComplex} where B;args...) = $fun(vectorize(M),Real(angle(t));args...)
end
Makie.mesh(t::TensorField{B,<:AbstractComplex,2} where B,f::Function;args...) = Makie.mesh(vectorize(t),f(t);args...)
Makie.mesh!(t::TensorField{B,<:AbstractComplex,2} where B,f::Function;args...) = Makie.mesh!(vectorize(t),f(t);args...)
Makie.mesh(M::TensorField{B,<:AbstractComplex,2} where B,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.mesh(vectorize(M),Real(angle(t));args...)
Makie.mesh!(M::TensorField{B,<:AbstractComplex,2} where B,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.mesh!(vectorize(M),Real(angle(t));args...)
Makie.mesh(M::TensorField{B,<:AbstractComplex,2} where B,t::TensorField{B,<:AbstractReal,2} where B;args...) = Makie.mesh(vectorize(M),Real(t);args...)
Makie.mesh!(M::TensorField{B,<:AbstractComplex,2} where B,t::TensorField{B,<:AbstractReal,2} where B;args...) = Makie.mesh!(vectorize(M),Real(t);args...)
Makie.mesh(M::TensorField,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.mesh(vectorize(M),Real(angle(t));args...)
Makie.mesh!(M::TensorField,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.mesh!(vectorize(M),Real(angle(t));args...)
Makie.streamplot(M::TensorField{B,<:AbstractComplex,2} where B,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.streamplot(vectorize(M),vectorize(t);args...)
Makie.streamplot!(M::TensorField{B,<:AbstractComplex,2} where B,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.streamplot!(vectorize(M),vectorize(t);args...)
Makie.streamplot(M::TensorField,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.streamplot(M,vectorize(t);args...)
Makie.streamplot!(M::TensorField,t::TensorField{B,<:AbstractComplex,2} where B;args...) = Makie.streamplot!(M,vectorize(t);args...)
for fun ∈ (:streamplot,:streamplot!)
    @eval function Makie.$fun(M::VectorField,m::VectorField{<:Coordinate{<:Chain{V}},<:Chain,3,<:RealSpace{3}};args...) where V
        makietransform(M,Makie.$fun(m;streamargs(args)...),Val(3))
    end
end
for fun ∈ (:volume,:volume!,:contour,:contour!)
    @eval function Makie.$fun(M::VectorField,m::VectorField{<:Coordinate{<:Chain{V}},<:AbstractReal,3,<:RealSpace{3}};args...) where V
        makietransform(M,Makie.$fun(m;args...),Val(3))
    end
end
for fun ∈ (:contour,:contour!,:contourf,:contourf!)
    @eval begin
        function Makie.$fun(M::VectorField,m::TensorField{<:Coordinate{<:Chain{V}},<:AbstractReal,2,<:RealSpace{2}};args...) where V
            makietransform(M,Makie.$fun(m;args...),Val(2))
        end
        function Makie.$fun(M::VectorField,m::TensorField{<:Coordinate{<:Chain{V}},<:AbstractReal,3,<:RealSpace{3}};args...) where V
            makietransform(M,Makie.$fun(m;args...),Val(3))
        end
    end
end
for fun ∈ (:contour3d,:contour3d!)
    @eval function Makie.$fun(M::VectorField,m::VectorField{<:Coordinate{<:Chain{V}},<:AbstractReal,2,<:RealSpace{2}};args...) where V
        makietransform(M,Makie.$fun(m;args...),Val(3))
    end
end

Makie.convert_arguments(P::Type{<:Lines},t::RealFunction) = (Real.(points(t)),Real.(fiber(t)))
Makie.convert_arguments(P::Type{<:Lines},t::AbstractCurve) = (Makie.Point.(vec(fiber(t))),)
Makie.convert_arguments(P::Type{<:Lines},t::ComplexMap{B,F,1} where {B,F}) = (Cartan.realvalue.(fiber(t)),Cartan.imagvalue.(fiber(t)))
for lines ∈ (:lines,:lines!,:linesegments,:linesegments!)
    @eval begin
        Makie.$lines(t::RectangleMap;args...) = Makie.$lines(boundarycomponents(t);args...)
        Makie.$lines(t::HyperrectangleMap;args...) = Makie.$lines(boundarycomponents(t);args...)
        function Makie.$lines(t::ScalarMap;args...)
            if isdiscontinuous(t)
                Makie.$lines(base(graphbundle(t));args...)
            else
                Makie.$lines(TensorField(GridBundle{1}(base(t)),fiber(t));args...)
            end
        end
        Makie.$lines(t::SpaceCurve,f::RealFunction;args...) = Makie.$lines(vec(fiber(t));color=Real.(vec(fiber(f))),args...)
        Makie.$lines(t::PlaneCurve,f::RealFunction=speed;args...) = Makie.$lines(vec(fiber(t));color=Real.(vec(fiber(f))),args...)
        Makie.$lines(t::RealFunction,f::RealFunction;args...) = Makie.$lines(Real.(points(t)),Real.(fiber(t));color=Real.(vec(fiber(f))),args...)
        Makie.$lines(t::AbstractCurve,f::Function=speed;args...) = Makie.$lines(t,f(t);args...)
        Makie.$lines(t::ComplexMap{B,F,1},f::Function=speed;args...) where {B<:Coordinate{<:AbstractReal},F} = Makie.$lines(t,f(t);args...)
        Makie.$lines(t::ComplexMap{B,F,1},f::RealFunction;args...) where {B<:Coordinate{<:AbstractReal},F} = Makie.$lines(Cartan.realvalue.(fiber(t)),Cartan.imagvalue.(fiber(t));color=Real.(vec(fiber(f))),args...)
        #Makie.$lines(t::TensorField{B,F<:AbstractReal,N,<:SimplexBundle};args...) = Makie.$lines(TensorField(GridBundle{1}(base(t)),fiber(t));args...)
    end
end
#Makie.lines(t::TensorField{B,F,1};args...) where {B<:Coordinate{<:AbstractReal},F<:AbstractReal} = linegraph(t;args...)
#Makie.lines!(t::TensorField{B,F,1};args...) where {B<:Coordinate{<:AbstractReal},F<:AbstractReal} = linegraph(t;args...)
for fun ∈ (:linegraph,:linegraph!)
    @eval begin
        $fun(t::SurfaceGrid;args...) = $fun(graph(t);args...)
        $fun(t::SurfaceGrid,fun;args...) = $fun(graph(t),fun;args...)
        $fun(t::TensorField{B,<:AbstractReal,2,<:FiberProductBundle} where B;args...) = $fun(TensorField(GridBundle(base(t)),fiber(t)))
    end
end
linegraph(t::RealFunction;args...) = Makie.lines(Real.(points(t)),Real.(value.(fiber(t)));args...)
linegraph!(t::RealFunction;args...) = Makie.lines!(Real.(points(t)),Real.(value.(fiber(t)));args...)
function linegraph(t::GradedField{G,B,F,1} where G;args...) where {B<:Coordinate{<:AbstractReal},F}
    x,y = Real.(points(t)),value.(fiber(t))
    out = Makie.lines(x,Real.(getindex.(y,1));args...)
    display(out)
    for i ∈ 2:Grassmann.binomial(mdims(fiber(t)),grade(t))
        Makie.lines!(x,Real.(getindex.(y,i));args...)
    end
    return out
end
function linegraph!(t::GradedField{G,B,F,1} where G;args...) where {B<:Coordinate{<:AbstractReal},F}
    x,y = Real.(points(t)),value.(fiber(t))
    Makie.lines!(x,Real.(getindex.(y,1));args...)
    for i ∈ 2:Grassmann.binomial(mdims(fiber(t)),grade(t))
        Makie.lines!(x,Real.(getindex.(y,i));args...)
    end
end
function Makie.lines(t::IntervalMap{B,<:TensorOperator},f::Function=speed;args...) where B<:Coordinate{<:AbstractReal}
    out = Makie.lines(getindex.(t,1),f;args...)
    for i ∈ 2:mdims(eltype(fiber(t)))
        Makie.lines!(getindex.(t,i),f;args...)
    end
    return out
end
function Makie.lines!(t::IntervalMap{B,<:TensorOperator},f::Function=speed;args...) where B<:Coordinate{<:AbstractReal}
    Makie.lines!(getindex.(t,1),f;args...)
    for i ∈ 2:mdims(eltype(fiber(t)))
        Makie.lines!(getindex.(t,i),f;args...)
    end
end
function Makie.lines(M::AbstractCurve,t::IntervalMap{B,<:TensorOperator},f::Function=speed;args...) where B<:Coordinate{<:AbstractReal}
    out = Makie.lines(M+getindex.(t,1),f;args...)
    for i ∈ 2:mdims(eltype(fiber(t)))
        Makie.lines!(M+getindex.(t,i),f;args...)
    end
    return out
end
function Makie.lines!(M::AbstractCurve,t::IntervalMap{B,<:TensorOperator},f::Function=speed;args...) where B<:Coordinate{<:AbstractReal}
    Makie.lines!(M+getindex.(t,1),f;args...)
    for i ∈ 2:mdims(eltype(fiber(t)))
        Makie.lines!(M+getindex.(t,i),f;args...)
    end
end

for (fun,pla) ∈ ((:tangentbundle,:planesbundle),(:tangentbundle!,:planesbundle!))
    @eval $fun(M::TensorField{B,<:Chain{V,1} where V,2} where B,t=jacobian(M);args...) = $pla(M,t;args...)
end
for (fun,arr) ∈ ((:tangentbundle,:arrowsbundle),(:tangentbundle!,:arrowsbundle!))
    @eval $fun(M::TensorField{B,<:Chain{V,1} where V,1} where B,t::VectorField=gradient(M);args...) = $arr(M,t;args...)
end
for (fun,pla) ∈ ((:normalbundle,:planesbundle),(:normalbundle!,:planesbundle!))
    @eval $fun(M::TensorField{B,<:Chain{V,1} where V,2} where B,t=normalframe(M);args...) = $pla(M,t;args...)
end
for (fun,arr) ∈ ((:normalbundle,:arrowsbundle),(:normalbundle!,:arrowsbundle!))
    @eval $fun(M::TensorField{B,<:Chain{V,1} where V,1} where B,t::VectorField=normalframe(M);args...) = $arr(M,t;args...)
end

for (fun,arr) ∈ ((:planesbundle,:arrows),(:planesbundle!,:arrows!))
    @eval function $fun(b::VectorField,f::TensorField{B,<:TensorOperator} where B;poly=false,args...)
        M,t,kwargs = gridargs(M,t,args)
        s = Cartan.spacing(M)/minimum(value(sum(map.(norm,fiber(value(t))))/length(t)))
        out = Makie.$arr(M,TensorField(base(t),sum.(value.(value.(fiber(t)))));argarrows(t,s/2)...)
        if poly
        v = vec(fiber(t)*(s/2))
        Makie.poly!(unorientedpoly.(vec(fiber(M)),getindex.(v,1),getindex.(v,2));kwargs...)
        else
        display(out)
        for ij ∈ ProductTopology(size(M)...)
            v = fiber(t)[ij...]*(s/2)
            Makie.mesh!(Cartan.unorientedplane(fiber(M)[ij...],v[1],v[2]);kwargs...)
        end
        end
        return out
    end
end

for (fun,arr) ∈ ((:spacesbundle,:arrows),(:spacesbundle!,:arrows!))
    @eval function $fun(b::VectorField,f::TensorField{B,<:TensorOperator} where B;poly=false,args...)
        M,t,kwargs = gridargs(b,f,args)
        s = Cartan.spacing(M)/minimum(value(sum(map.(norm,fiber(value(t))))/length(t)))
        out = Makie.$arr(M,TensorField(base(t),sum.(value.(value.(fiber(t)))));argarrows(t,s/2)...)
        if poly
        v = vec(fiber(t)*(s/2))
        v1,v2,v3 = getindex.(v,1),getindex.(v,2),getindex.(v,3)
        Makie.poly!(unorientedpoly.(vec(fiber(M)),v1,v2);kwargs...)
        Makie.poly!(unorientedpoly.(vec(fiber(M)),v1,v3);kwargs...)
        Makie.poly!(unorientedpoly.(vec(fiber(M)),v2,v3);kwargs...)
        else
        display(out)
        for ij ∈ ProductTopology(size(M)...)
            p,v = fiber(M)[ij...],fiber(t)[ij...]*(s/2)
            Makie.mesh!(Cartan.unorientedplane(p,v[1],v[2]);kwargs...)
            Makie.mesh!(Cartan.unorientedplane(p,v[1],v[3]);kwargs...)
            Makie.mesh!(Cartan.unorientedplane(p,v[2],v[3]);kwargs...)
        end
        end
        return out
    end
end

for (fun,sca) ∈ ((:arrowsbundle,:scatter),(:arrowsbundle!,:scatter!))
    @eval begin
        function $fun(b::VectorField,f::VectorField;args...)
            M,t,kwargs = gridargs(b,f,args)
            s = Cartan.spacing(M)/(sum(fiber(norm(t)))/length(t))
            out = Makie.$sca(vec(fiber(M)))
            Makie.arrows!(M,t;argarrows(t,s/2)...,kwargs...)
            Makie.arrows!(M,-t;argarrows(t,s/2)...,kwargs...)
            return out
        end
        function $fun(b::VectorField,f::TensorField{B,<:TensorOperator} where B;args...)
            M,t,kwargs = gridargs(b,f,args)
            s = Cartan.spacing(M)/minimum(value(sum(map.(norm,fiber(value(t))))/length(t)))
            out = Makie.$sca(vec(fiber(M)))
            Makie.arrows!(M,t;argarrows(t,s/2)...,kwargs...)
            Makie.arrows!(M,-t;argarrows(t,s/2)...,kwargs...)
            return out
        end
    end
end

for (fun,arr,pln,spa) ∈ ((:scaledfield,:scaledarrows,:scaledplanes,:scaledspaces),(:scaledfield!,:scaledarrows!,:scaledplanes!,:scaledspaces!),(:scaledbundle,:arrowsbundle,:planesbundle,:spacesbundle),(:scaledbundle!,:arrowsbundle!,:planesbundle!,:spacesbundle!))
    @eval begin
        $fun(M::VectorField,t::VectorField;args...) = $arr(M,t;args...)
        function $fun(M::VectorField,t::TensorField{B,<:TensorOperator} where B;args...)
            N = mdims(fibertype(t))
            N==1 ? $arr(M,t;args...) : N==2 ? $pln(M,t;args...) : $spa(M,t;args...)
        end
    end
end

for (fun,pla) ∈ ((:scaledplanes,:planes),(:scaledplanes!,:planes!),(:scaledspaces,:spaces),(:scaledspaces!,:spaces!))
    @eval function $fun(b::VectorField,f::TensorField{B,<:TensorOperator} where B;args...)
        M,t,kwargs = gridargs(b,f,args)
        s = Cartan.spacing(M)/minimum(value(sum(map.(norm,fiber(value(t))))/length(t)))
        $pla(M,t;lengthscale=s/2,kwargs...)
    end
end

for (fun,msh,pol) ∈ ((:planes,:mesh,:poly),(:planes!,:mesh!,:poly!))
    @eval function $fun(b::VectorField,f::TensorField{B,<:TensorOperator} where B;lengthscale=1,poly=false,args...)
        M,t,kwargs = gridargs(b,f,args)
        out = if poly
        v = vec(fiber(t)*lengthscale)
        Makie.$pol(orientedpoly.(vec(fiber(M)),getindex.(v,1),getindex.(v,2));kwargs...)
        else
        #display(out)
        for ij ∈ ProductTopology(size(M)...)
            v = fiber(t)[ij...]*lengthscale
            Makie.$msh(Cartan.orientedplane(fiber(M)[ij...],v[1],v[2]);kwargs...)
        end
        end
        Makie.scatter!(M,color=:black)
        #Makie.arrows!(M,TensorField(base(t),sum.(value.(value.(fiber(t)))));argarrows(t,lengthscale)...)
        return out
    end
end

for (fun,arr) ∈ ((:spaces,:arrows),(:spaces!,:arrows!))
    @eval function $fun(b::VectorField,f::TensorField{B,<:TensorOperator} where B;lengthscale=1,poly=false,args...)
        M,t,kwargs = gridargs(b,f,args)
        out = Makie.$arr(M,TensorField(base(t),sum.(value.(value.(fiber(t)))));argarrows(t,lengthscale)...,kwargs...)
        if poly
        v = vec(fiber(t)*lengthscale)
        v1,v2,v3 = getindex.(v,1),getindex.(v,2),getindex.(v,3)
        Makie.poly!(orientedpoly.(vec(fiber(M)),v1,v2))
        Makie.poly!(orientedpoly.(vec(fiber(M)),v1,v3))
        Makie.poly!(orientedpoly.(vec(fiber(M)),v2,v3))
        else
        display(out)
        for ij ∈ ProductTopology(size(M)...)
            p,v = fiber(M)[ij...],fiber(t)[ij...]*lengthscale
            Makie.mesh!(Cartan.orientedplane(p,v[1],v[2]))
            Makie.mesh!(Cartan.orientedplane(p,v[1],v[3]))
            Makie.mesh!(Cartan.orientedplane(p,v[2],v[3]))
        end
        end
        return out
    end
end

for fun ∈ (:arrows,:arrows!)
    @eval begin
        $(Symbol(:scaled,fun))(t::VectorField;args...) = $(Symbol(:scaled,fun))(TensorField(base(t)),t;args...)
        $(Symbol(:scaled,fun))(t::TensorField{B,<:TensorOperator,N,<:GridBundle} where {B,N};args...) = $(Symbol(:scaled,fun))(TensorField(base(t)),t)
        function $(Symbol(:scaled,fun))(b::VectorField,f::VectorField;args...)
            M,t,kwargs = gridargs(b,f,args)
            s = Cartan.spacing(M)/(sum(fiber(norm(t)))/length(t))
            Makie.$fun(M,t;argarrows(t,s/3,s/17)...,kwargs...)
        end
        function $(Symbol(:scaled,fun))(b::VectorField,f::TensorField{B,<:TensorOperator} where B;args...)
            M,t,kwargs = gridargs(b,f,args)
            s = Cartan.spacing(M)/maximum(value(sum(map.(norm,fiber(value(t))))/length(t)))
            Makie.$fun(M,t;argarrows(t,s/3,s/17)...,kwargs...)
        end
    end
end
for fun ∈ (:arrows,:arrows!,:arrows2d,:arrows2d!,:arrows3d,:arrows3d!)
    @eval begin
        function Makie.$fun(b::VectorField,f::TensorField{B,<:TensorOperator,N,<:GridBundle} where B;args...) where N
            M,t,kwargs = gridargs(b,f,args)
            Makie.$fun(TensorField(fiber(M),fiber(t));kwargs...)
        end
    end
end
for (fun,fun!) ∈ ((:arrows,:arrows!),(:arrows2d,:arrows2d!),(:arrows3d,:arrows3d!))
    @eval begin
        function Makie.$fun(t::VectorField{<:Coordinate{<:Chain},<:TensorOperator,2,<:RealSpace{2}};args...)
            out = Makie.$fun(getindex.(t,1);args...)
            for i ∈ 2:mdims(eltype(fiber(t)))
                Makie.$fun!(getindex.(t,i);args...)
            end
            return out
        end
        function Makie.$fun!(t::VectorField{<:Coordinate{<:Chain},<:TensorOperator,2,<:RealSpace{2}};args...)
            Makie.$fun!(getindex.(t,1);args...)
            for i ∈ 2:mdims(eltype(fiber(t)))
                Makie.$fun!(getindex.(t,i);args...)
            end
        end
    end
end
for (fun,fun!) ∈ ((:arrows,:arrows!),(:arrows2d,:arrows2d!),(:arrows3d,:arrows3d!),(:streamplot,:streamplot!))
    @eval begin
        function Makie.$fun(t::TensorField{<:Coordinate{<:Chain},<:TensorOperator,N,<:GridBundle};args...) where N
            out = Makie.$fun(getindex.(t,1);args...)
            for i ∈ 2:mdims(eltype(fiber(t)))
                Makie.$fun!(getindex.(t,i);args...)
            end
            return out
        end
        function Makie.$fun!(t::TensorField{<:Coordinate{<:Chain},<:TensorOperator,N,<:GridBundle};args...) where N
            Makie.$fun!(getindex.(t,1);args...)
            for i ∈ 2:mdims(eltype(fiber(t)))
                Makie.$fun!(getindex.(t,i);args...)
            end
        end
    end
end
function Makie.streamplot(t::TensorField{<:Coordinate{<:Chain},<:TensorOperator,2,<:RealSpace{2}},m::U;args...) where U<:Union{<:VectorField,<:Function}
    out = Makie.streamplot(getindex.(t,1),m;args...)
    for i ∈ 2:mdims(eltype(fiber(t)))
        Makie.streamplot!(getindex.(t,i),m;args...)
    end
    return out
end
function Makie.streamplot!(t::TensorField{<:Coordinate{<:Chain},<:TensorOperator,2,<:RealSpace{2}},m::U;args...) where U<:Union{<:VectorField,<:Function}
    Makie.streamplot!(getindex.(t,1),m;args...)
    for i ∈ 2:mdims(eltype(fiber(t)))
        Makie.streamplot!(getindex.(t,i),m;args...)
    end
end

for fun ∈ (:(Makie.Volume),:(Makie.Contour),:(Makie.Voxels))
    @eval function Makie.convert_arguments(P::Type{<:$fun},t::VolumeGrid)
        p = points(t).v
        (Makie.:..(p[1][1],p[1][end]),Makie.:..(p[2][1],p[2][end]),Makie.:..(p[3][1],p[3][end]),Real.(fiber(resample(t))))
    end
end
Makie.convert_arguments(P::Type{<:Makie.VolumeSlices},t::VolumeGrid) = (points(t).v...,Real.(fiber(t)))
Makie.convert_arguments(P::Type{<:Makie.Surface},t::SurfaceGrid) = (points(t).v...,Real.(fiber(t)))
Makie.convert_arguments(P::Type{<:Makie.Surface},t::TensorField{B,<:AbstractReal,2,<:FiberProductBundle} where B) = (TensorField(GridBundle(base(t)),fiber(t)),)
for fun ∈ (:surface,:surface!)
    @eval begin
        Makie.$fun(t::SurfaceGrid;args...) = Makie.$fun(points(t).v...,Real.(fiber(t));color=fiber(Real(t)),args...)
        Makie.$fun(t::SurfaceGrid,f::Function;args...) = Makie.$fun(points(t).v...,Real.(fiber(t));color=Real.(abs.(fiber(f(Real(t))))),args...)
        Makie.$fun(t::ComplexMap{B,<:AbstractComplex,2,<:RealSpace{2}} where B;args...) = Makie.$fun(points(t).v...,Real.(radius.(fiber(t)));color=Real.(angle.(fiber(t))),colormap=:twilight,args...)
        Makie.$fun(t::TensorField{B,<:AbstractReal,2,<:FiberProductBundle} where B;args...) = Makie.$fun(TensorField(GridBundle(base(t)),fiber(t));args...)
        function Makie.$fun(t::GradedField{G,B,F,2,<:RealSpace{2}} where G,f::Function=gradient_fast;args...) where {B,F<:Chain}
            x,y = points(t),value.(fiber(t))
            yi = Real.(getindex.(y,1))
            out = Makie.$fun(x.v...,yi;color=Real.(abs.(fiber(f(x→yi)))),args...)
            for i ∈ 2:Grassmann.binomial(mdims(eltype(fiber(t))),grade(t))
                yi = Real.(getindex.(y,i))
                Makie.$(funsym(fun))(x.v...,yi;color=Real.(abs.(fiber(f(x→yi)))),args...)
            end
            return out
        end
    end
end
for (fun,fun!) ∈ ((:contour,:contour!),(:contour3d,:contour3d!))
    @eval begin
        function Makie.$fun(t::ComplexMap{B,<:AbstractComplex,2,<:RealSpace{2}} where B;args...)
            out = Makie.$fun(real(t);args...)
            Makie.$fun!(imag(t);args...)
            return out
        end
        function Makie.$fun!(t::ComplexMap{B,<:AbstractComplex,2,<:RealSpace{2}} where B;args...)
            out = Makie.$fun!(real(t);args...)
            Makie.$fun!(imag(t);args...)
            return out
        end
    end
end
for fun ∈ (:(Makie.Contour),:(Makie.Contourf),:(Makie.Contour3d))
    @eval Makie.convert_arguments(P::Type{<:$fun},t::ComplexMap{B,<:AbstractComplex,2,<:RealSpace{2}} where B) = (points(t).v...,Real.(radius.(fiber(t))))
end
Makie.convert_arguments(P::Type{<:Makie.Heatmap},t::ComplexMap{B,<:AbstractComplex,2,<:RealSpace{2}} where B) = (points(t).v...,Real.(angle.(fiber(t))))
#=for fun ∈ (:heatmap,:heatmap!)
    @eval begin
        Makie.$fun(t::ComplexMap{B,<:AbstractComplex,2,<:RealSpace{2}} where B;args...) = Makie.$fun(points(t).v...,Real.(angle.(fiber(t)));colormap=:twilight,args...)
    end
end=#
for fun ∈ (:(Makie.Contour),:(Makie.Contourf),:(Makie.Contour3d),:(Makie.Heatmap))
    @eval begin
        Makie.convert_arguments(P::Type{<:$fun},t::TensorField{B,<:AbstractReal,2,<:RealSpace{2}} where B) = (points(t).v...,Real.(fiber(t)))
        Makie.convert_arguments(P::Type{<:$fun},t::TensorField{B,<:AbstractReal,2,<:FiberProductBundle} where B) = Makie.convert_arguments(P,TensorField(GridBundle(base(t)),fiber(t)))
    end
end
for fun ∈ (:contour,:contour!,:contourf,:contourf!,:contour3d,:contour3d!,:heatmap,:heatmap!)
    @eval function Makie.$fun(t::TensorField{B,F,2,<:RealSpace{2}};args...) where {B,G,F<:Chain{V,G} where V}
        x,y = points(t),value.(fiber(t))
        out = Makie.$fun(x.v...,Real.(getindex.(y,1));args...)
        for i ∈ 2:Grassmann.binomial(mdims(eltype(fiber(t))),G)
            Makie.$(funsym(fun))(x.v...,Real.(getindex.(y,i));args...)
        end
        return out
    end
end
Makie.convert_arguments(P::Type{<:Makie.Wireframe},t::SurfaceGrid) = Makie.convert_arguments(P,graph(t))
Makie.convert_arguments(P::Type{<:Makie.Wireframe},t::TensorField{B,<:AbstractReal,2,<:FiberProductBundle} where B) = Makie.convert_arguments(P,TensorField(GridBundle(base(t)),fiber(t)))
#=for fun ∈ (:wireframe,:wireframe!)
    @eval begin
        Makie.$fun(t::SurfaceGrid;args...) = Makie.$fun(graph(t);args...)#gridargs(t,Makie.$fun,args)...)
        Makie.$fun(t::TensorField{B,<:AbstractReal,2,<:FiberProductBundle} where B;args...) = Makie.$fun(TensorField(GridBundle(base(t)),fiber(t));args...)
    end
end=#

import Cartan: point2chain, makietransform, streamargs
quatf3vec(q) = q * Makie.Vec3f(0,0,1)
chain3vec(x) = Makie.Vec3(x[1],x[2],x[3])
chain3quatf(x) = Makie.to_rotation(chain3vec(x))

function makietransform(M,st::Makie.FigureAxisPlot,N::Val)
    fig,ax,pl = st
    makietransform(M,pl,N)
    return st
end
function makietransform(M,pl,::Val{N}) where N
    pl.transformation.transform_func[] = Makie.PointTrans{N}() do p
        return Makie.Point(M(p))
    end
    return pl
end

to_interval(x) = Makie.ClosedInterval(x[1],x[end])

Makie.convert_arguments(P::Type{<:Makie.StreamPlot},t::ScalarField{<:Coordinate{<:Chain},<:AbstractReal,N,<:RealSpace} where N) = Makie.convert_arguments(P,gradient_fast(t))
Makie.convert_arguments(P::Type{<:Makie.StreamPlot},t::ScalarMap) = Makie.convert_arguments(P,gradient_fast(t))
Makie.convert_arguments(P::Type{<:Makie.StreamPlot},t::VectorField{R,F,1,<:SimplexBundle} where {R,F}) = (p->Makie.Point(t(Chain(one(eltype(p)),p.data...))),Makie.Rect(points(t)))
Makie.convert_arguments(P::Type{<:Makie.StreamPlot},t::VectorField{<:Coordinate{<:Chain},F,N,<:RealSpace} where {F,N}) = ((p->Makie.Point(t(Chain(p.data...)))),Makie.Rect(points(t)))
Makie.convert_arguments(P::Type{<:Makie.StreamPlot},t::VectorField{B,<:AbstractReal,2,<:FiberProductBundle} where B) = Makie.convert_arguments(P,TensorField(GridBundle(base(t)),fiber(t)))
for fun ∈ (:streamplot,:streamplot!)
    @eval begin
        #Makie.$fun(f::Function,t::Rectangle;args...) = Makie.$fun(f,t.v...;args...)
        #Makie.$fun(f::Function,t::Hyperrectangle;args...) = Makie.$fun(f,t.v...;args...)
        Makie.$fun(m::ScalarField{<:Coordinate{<:Chain},<:AbstractReal,N,<:RealSpace} where N;args...) = Makie.$fun(gradient_fast(m);args...)
        Makie.$fun(M::VectorField,m::ScalarField{<:Coordinate{<:Chain},<:AbstractReal,N,<:RealSpace} where N;args...) = Makie.$fun(M,gradient_fast(m);args...)
        Makie.$fun(m::ScalarMap,dims...;args...) = Makie.$fun(gradient_fast(m),dims...;args...)
        Makie.$fun(m::VectorField{R,F,1,<:SimplexBundle} where {R,F},dims::Union{<:Makie.ClosedInterval,<:AbstractRange}...;args...) = Makie.$fun(p->Makie.Point(m(Chain(one(eltype(p)),p.data...))),dims...;args...)
        function Makie.$fun(m::VectorField{<:Coordinate{<:Chain},F,N,<:RealSpace} where {F,N};args...)
            if Cartan.isrange(m)
                Makie.$fun(m,points(m).v...;args...)
            else
                Makie.$fun(p->Makie.Point(m(Chain(p.data...))),to_interval.(split(points(m)))...;streamargs(m,args)...)
            end
        end
        Makie.$fun(m::VectorField{<:Coordinate{<:Chain},F,N,<:RealSpace} where {F,N},dims::Union{<:Makie.ClosedInterval,<:AbstractRange}...;args...) = Makie.$fun(p->Makie.Point(m(Chain(p.data...))),dims...;streamargs(m,args)...)
        Makie.$fun(M::VectorField,f::Function;args...) = Makie.$fun(M,f.(M);args...)
        function Makie.$fun(M::VectorField,m::VectorField{<:Coordinate{<:Chain{V}},<:Chain,2,<:RealSpace{2}};args...) where V
            dim = mdims(fibertype(M)) ≠ 2
            kwargs = streamargs(dim,args)
            st = if dim
                w,gs = Cartan.widths(points(m)),kwargs[:gridsize]
                scale = 0.2sqrt(surfacearea(M)/prod(w))
                Makie.$fun(p->(z=m(p);Makie.Point(z[1],z[2],0)),points(m).v...,Makie.ClosedInterval(-1e-15,1e-15);arrow_size=scale*minimum(w)/minimum((gs[1],gs[2])),kwargs...)
            else
                Makie.$fun(m;kwargs...)
            end
            $(fun≠:streamplot ? :pl : :((fig,ax,pl))) = st
            if dim
                makietransform(M,st,Val(3))
                #jac,arr = jacobian(M),pl.plots[2]
                #arr.rotation[] = chain3quatf.(jac.(point2chain.(arr.args.value[][1],V)).⋅point2chain.(quatf3vec.(arr.rotation[]),V))
            else
                xs = getindex.(fiber(M),1); ys = getindex.(fiber(M),2)
                $(fun≠:streamplot ? nothing : :(ax.limits = ((minimum(xs),maximum(xs)),(minimum(ys),maximum(ys)))))
                makietransform(M,st,Val(2))
            end
            return st
        end
    end
end

for (fun,fun2,fun3) ∈ ((:arrows,:arrows2d,:arrows3d),(:arrows!,:arrows2d!,:arrows3d!))
    @eval begin
        function Makie.$fun(t::VectorField;args...)
            mdims(fibertype(t))≠3 ? Makie.$fun2(t;args...) : Makie.$fun3(t;args...)
        end
        function Makie.$fun(b::VectorField,f::VectorField;args...)
            M,t,kwargs = gridargs(b,f,args)
            mdims(fibertype(M))≠3 ? Makie.$fun2(M,t;kwargs...) : Makie.$fun3(M,t;kwargs...)
        end
    end
end
for fun ∈ (:(Makie.Arrows2D),:(Makie.Arrows3D))
    @eval begin
        Makie.convert_arguments(P::Type{<:$fun},t::VectorField{<:Coordinate{<:Chain{W,L,F,2} where {W,L,F}},<:Chain{V,G,T,2} where {V,G,T},2,<:AlignedRegion{2}}) = Makie.convert_arguments(P,points(t).v...,getindex.(fiber(t),1),getindex.(fiber(t),2))
        Makie.convert_arguments(P::Type{<:$fun},t::VectorField{<:Coordinate{<:Chain},<:Chain,2,<:RealSpace{2}}) = Makie.convert_arguments(P,Makie.Point.(vec(points(t))),Makie.Point.(vec(fiber(t))))
        Makie.convert_arguments(P::Type{<:$fun},t::VectorField{<:Coordinate{<:Chain},F,N,<:GridBundle} where {F,N}) = Makie.convert_argument(P,vec(Makie.Point.(points(t))),vec(Makie.Point.(fiber(t))))
    end
end
for fun ∈ (:arrows2d,:arrows3d,:arrows2d!,:arrows3d!)
    @eval begin
        #Makie.$fun(t::ScalarField{<:Coordinate{<:Chain},F,2,<:RealSpace{2}} where F;args...) = Makie.$fun(vec(Makie.Point.(fiber(graph(Real(t))))),vec(Makie.Point.(fiber(normal(Real(t)))));args...)
        function Makie.$fun(f::VectorField{<:Coordinate{<:Chain{W,L,F,2} where {W,L,F}},<:Chain{V,G,T,2} where {V,G,T},2,<:AlignedRegion{2}};args...)
            t,kwargs = gridargs(f,args)
            Makie.$fun(points(t).v...,getindex.(fiber(t),1),getindex.(fiber(t),2);kwargs...)
        end
        function Makie.$fun(f::VectorField{<:Coordinate{<:Chain},<:Chain,2,<:RealSpace{2}};args...)
            t,kwargs = gridargs(f,args)
            Makie.$fun(Makie.Point.(vec(points(t))),Makie.Point.(vec(fiber(t)));kwargs...)
        end
        function Makie.$fun(f::VectorField{<:Coordinate{<:Chain},F,N,<:GridBundle} where {F,N};args...)
            t,kwargs = gridargs(f,args)
            Makie.$fun(vec(Makie.Point.(points(t))),vec(Makie.Point.(fiber(t)));kwargs...)
        end
        function Makie.$fun(b::VectorField,f::VectorField;args...)
            M,t,kwargs = gridargs(b,f,args)
            Makie.$fun(vec(Makie.Point.(fiber(M))),vec(Makie.Point.(fiber(t)));kwargs...)
        end
        #Makie.$fun(t::Rectangle,f::Function;args...) = Makie.$fun(t.v...,f;args...)
        #Makie.$fun(t::Hyperrectangle,f::Function;args...) = Makie.$fun(t.v...,f;args...)
    end
end

Makie.arrows(t::TensorField{B,F,N,<:SimplexBundle} where {B,F,N};args...) = Makie.arrows(Makie.Point.(↓(Manifold(base(t))).(points(t))),Makie.Point.(fiber(t));args...)
Makie.arrows!(t::TensorField{B,F,N,<:SimplexBundle} where {B,F,N};args...) = Makie.arrows!(Makie.Point.(↓(Manifold(base(t))).(points(t))),Makie.Point.(fiber(t));args...)

Makie.convert_arguments(P::Makie.PointBased, a::SimplexBundle) = Makie.convert_arguments(P, vec(points(a)))
Makie.convert_single_argument(a::LocalFiber) = Makie.convert_arguments(P,Makie.Point(a))

#Makie.scatter(t::TensorField{B,F,N,<:SimplexBundle} where {B,F,N};args...) = Makie.scatter(submesh(base(t))[:,1],fiber(t);args...)
#Makie.scatter!(t::TensorField{B,F,N,<:SimplexBundle} where {B,F,N};args...) = Makie.scatter!(submesh(base(t))[:,1],fiber(t);args...)
Makie.convert_arguments(P::Type{<:Makie.Scatter},t::RealFunction) = (points(t),fiber(t))
Makie.convert_arguments(P::Type{<:Makie.Scatter},t::TensorField) = (Makie.Point.(vec(fiber(t))),)
Makie.convert_arguments(P::Type{<:Makie.Scatter},t::SimplexBundle) = (submesh(p),)
Makie.convert_arguments(P::Type{<:Makie.Scatter},t::FaceBundle) = (submesh(fiber(means(p))),)

Makie.text(p::SimplexBundle;args...) = Makie.text(submesh(p);text=string.(vertices(p)),args...)
Makie.text!(p::SimplexBundle;args...) = Makie.text!(submesh(p);text=string.(vertices(p)),args...)
Makie.text(p::FaceBundle;args...) = Makie.text(submesh(fiber(means(p)));text=string.(subelements(p)),args...)
Makie.text!(p::FaceBundle;args...) = Makie.text!(submesh(fiber(means(p)));text=string.(subelements(p)),args...)

Makie.convert_arguments(P::Type{<:Makie.Lines},t::SimplexBundle) = (Makie.Point.(vec(points(p))),)
#Makie.lines(p::Vector{<:TensorAlgebra};args...) = Makie.lines(Makie.Point.(p);args...)
#Makie.lines!(p::Vector{<:TensorAlgebra};args...) = Makie.lines!(Makie.Point.(p);args...)
#Makie.lines(p::Vector{<:TensorTerm};args...) = Makie.lines(value.(p);args...)
#Makie.lines!(p::Vector{<:TensorTerm};args...) = Makie.lines!(value.(p);args...)
#Makie.lines(p::Vector{<:Chain{V,G,T,1} where {V,G,T}};args...) = Makie.lines(getindex.(p,1);args...)
#Makie.lines!(p::Vector{<:Chain{V,G,T,1} where {V,G,T}};args...) = Makie.lines!(getindex.(p,1);args...)

for (fun,lin,disp) ∈ ((:linegraph,:(Makie.lines),:display),(:linegraph!,:(Makie.lines!),:identity))
    @eval begin
        function $fun(M::TensorField{B,<:Chain,2,<:GridBundle} where B,f::Function=speed;args...)
            if haskey(args,:gridsize)
                wargs = Dict(args)
                delete!(wargs,:gridsize)
                kwargs = (;wargs...)
                n = args[:gridsize]
                out = variation!(M,$lin,Makie.lines!,n[1],f;kwargs...)
                Cartan._alteration(out,M,0.0,Makie.lines!,Makie.lines!,n[2],Val(false),f;kwargs...)
            #=elseif haskey(args,:arcgridsize)
                wargs = Dict(args)
                delete!(wargs,:arcgridsize)
                kwargs = (;wargs...)
                n = args[:arcgridsize]
                return fun(arcresample(t,args[:arcgridsize]);kwargs...)=#
            else
                out = variation!(M,$lin,Makie.lines!,f;args...)
                Cartan._alteration(out,M,0.0,Makie.lines!,Makie.lines!,Val(false),f;args...)
            end
        end
        #=function $fun(M::TensorField{B,<:Chain,2,<:GridBundle} where B,f::TensorField;args...)
            rf = fiber(Real(f))
            minmax = (minimum(rf),maximum(rf))
            if haskey(args,:gridsize)
                wargs = Dict(args)
                delete!(wargs,:gridsize)
                kwargs = (;wargs...)
                n = args[:gridsize]
                out = variation!(M,$lin,Makie.lines!,n[1],f;colorrange=minmax,kwargs...)
                Cartan._alteration(out,M,0.0,Makie.lines!,Makie.lines!,n[2],Val(false),f;colorrange=minmax,kwargs...)
            #=elseif haskey(args,:arcgridsize)
                wargs = Dict(args)
                delete!(wargs,:arcgridsize)
                kwargs = (;wargs...)
                n = args[:arcgridsize]
                return fun(arcresample(t,args[:arcgridsize]);kwargs...)=#
            else
                out = variation!(M,$lin,Makie.lines!,f;colorrange=minmax,args...)
                Cartan._alteration(out,M,0.0,Makie.lines!,Makie.lines!,Val(false),f;colorrange=minmax,args...)
            end
        end=#
        function $fun(v::TensorField{B,<:Chain,2,<:GridBundle} where B,f::TensorField;args...)
            rf = fiber(Real(f))
            minmax = (minimum(rf),maximum(rf))
            if haskey(args,:gridsize)
                wargs = Dict(args)
                delete!(wargs,:gridsize)
                kwargs = (;wargs...)
                n = args[:gridsize]
                x = resample(points(v).v[1],n[1])
                y = resample(points(v).v[2],n[2])
                xy = Values(x,y)
                out = $lin(Cartan.leaf(v,float(y[1]),1),Cartan.leaf(f,float(y[1]),1);colorrange=minmax,kwargs...)
                $disp(out)
                for k ∈ (1,2)
                    xk = xy[k]
                    for i ∈ 1:length(xk)
                        xi = float(xk[i])
                        Makie.lines!(Cartan.leaf(v,xi,k),Cartan.leaf(f,xi,k);colorrange=minmax,kwargs...)
                    end
                end
                return out
            #=elseif haskey(args,:arcgridsize)
                wargs = Dict(args)
                delete!(wargs,:arcgridsize)
                kwargs = (;wargs...)
                n = args[:arcgridsize]
                return fun(arcresample(t,args[:arcgridsize]);kwargs...)=#
            else
                out = $lin(Cartan.leaf(v,1,1),Cartan.leaf(f,1,1);colorrange=minmax,args...)
                $disp(out)
                for k ∈ (1,2)
                    for i ∈ 1:length(points(v).v[k])
                        Makie.lines!(Cartan.leaf(v,i,k),Cartan.leaf(f,i,k);colorrange=minmax,args...)
                    end
                end
                return out
            end
        end

        function $fun(v::TensorField{B,<:Chain,3,<:GridBundle} where B,f::Function=speed;args...)
            if haskey(args,:gridsize)
                wargs = Dict(args)
                delete!(wargs,:gridsize)
                kwargs = (;wargs...)
                n = args[:gridsize]
                x = resample(points(v).v[1],n[1])
                y = resample(points(v).v[2],n[2])
                z = resample(points(v).v[3],n[3])
                xyz = Values(x,y,z)
                out = $lin(Cartan.leaf2(v,float(y[1]),float(z[1]),1),f;kwargs...)
                $disp(out)
                c = (2,3),(1,3),(1,2)
                for k ∈ (1,2,3)
                    xk = xyz[c[k][1]]
                    for i ∈ 1:length(xk)
                        xi,yk = xk[i],xyz[c[k][2]]
                        for j ∈ 1:length(yk)
                            Makie.lines!(Cartan.leaf2(v,float(xi),float(yk[j]),k),f;kwargs...)
                        end
                    end
                end
                return out
            #=elseif haskey(args,:arcgridsize)
                wargs = Dict(args)
                delete!(wargs,:arcgridsize)
                kwargs = (;wargs...)
                n = args[:arcgridsize]
                return fun(arcresample(t,args[:arcgridsize]);kwargs...)=#
            else
                out = $lin(Cartan.leaf2(v,1,1,1),f;args...)
                $disp(out)
                c = (2,3),(1,3),(1,2)
                for k ∈ (1,2,3)
                    for i ∈ 1:length(points(v).v[c[k][1]])
                        for j ∈ 1:length(points(v).v[c[k][2]])
                            Makie.lines!(Cartan.leaf2(v,i,j,k),f;args...)
                        end
                    end
                end
                return out
            end
        end
        function $fun(v::TensorField{B,<:Chain,3,<:GridBundle} where B,f::TensorField;args...)
            rf = fiber(Real(f))
            minmax = (minimum(rf),maximum(rf))
            if haskey(args,:gridsize)
                wargs = Dict(args)
                delete!(wargs,:gridsize)
                kwargs = (;wargs...)
                n = args[:gridsize]
                x = resample(points(v).v[1],n[1])
                y = resample(points(v).v[2],n[2])
                z = resample(points(v).v[3],n[3])
                xyz = Values(x,y,z)
                out = $lin(Cartan.leaf2(v,float(y[1]),float(z[1]),1),Cartan.leaf2(f,float(y[1]),float(z[1]),1);colorrange=minmax,kwargs...)
                $disp(out)
                c = (2,3),(1,3),(1,2)
                for k ∈ (1,2,3)
                    xk = xyz[c[k][1]]
                    for i ∈ 1:length(xk)
                        xi,yk = float(xk[i]),xyz[c[k][2]]
                        for j ∈ 1:length(yk)
                            Makie.lines!(Cartan.leaf2(v,xi,float(yk[j]),k),Cartan.leaf2(f,xi,float(yk[j]),k);colorrange=minmax,kwargs...)
                        end
                    end
                end
                return out
            #=elseif haskey(args,:arcgridsize)
                wargs = Dict(args)
                delete!(wargs,:arcgridsize)
                kwargs = (;wargs...)
                n = args[:arcgridsize]
                return fun(arcresample(t,args[:arcgridsize]);kwargs...)=#
            else
                out = $lin(Cartan.leaf2(v,1,1,1),Cartan.leaf2(f,1,1,1);colorrange=minmax,args...)
                $disp(out)
                c = (2,3),(1,3),(1,2)
                for k ∈ (1,2,3)
                    for i ∈ 1:length(points(v).v[c[k][1]])
                        for j ∈ 1:length(points(v).v[c[k][2]])
                            Makie.lines!(Cartan.leaf2(v,i,j,k),Cartan.leaf2(f,i,j,k);colorrange=minmax,args...)
                        end
                    end
                end
                return out
            end
        end
    end
end

function Makie.linesegments(e::SimplexBundle;args...)
    sdims(immersion(e)) ≠ 2 && (return Makie.linesegments(edges(e)))
    Makie.linesegments(Grassmann.pointpair.(e[immersion(e)],↓(Manifold(e)));args...)
end
function Makie.linesegments!(e::SimplexBundle;args...)
    sdims(immersion(e)) ≠ 2 && (return Makie.linesegments!(edges(e)))
    Makie.linesegments!(Grassmann.pointpair.(e[immersion(e)],↓(Manifold(e)));args...)
end

for fun ∈ (:(Makie.Mesh),:(Makie.Wireframe))
    @eval begin
        Makie.convert_arguments(P::Type{<:$fun},M::GridBundle) = (Makie.GeometryBasics.Mesh(M),)
        function Makie.convert_arguments(P::Type{<:$fun},M::TensorField{B,<:Chain,2,<:GridBundle} where B)
            if string(Makie.current_backend()) == "CairoMakie"
                Makie.convert_arguments(P,GridBundle(fiber(M)))
            else
                (Makie.GeometryBasics.Mesh(GridBundle(fiber(M)),normal(M)),)
            end
        end
    end
end
Makie.convert_arguments(P::Type{<:Makie.Wireframe},M::TensorField) = Makie.convert_arguments(P,base(M))

#Makie.wireframe(t::ElementFunction;args...) = Makie.wireframe(value(base(t));color=Real.(fiber(t)),args...)
#Makie.wireframe!(t::ElementFunction;args...) = Makie.wireframe!(value(base(t));color=Real.(fiber(t)),args...)
Makie.wireframe(t::SimplexBundle;args...) = Makie.linesegments(edges(t);args...)
Makie.wireframe!(t::SimplexBundle;args...) = Makie.linesegments!(edges(t);args...)
for fun ∈ (:mesh,:mesh!)
    @eval Makie.$fun(M::GridBundle;args...) = Makie.$fun(Makie.GeometryBasics.Mesh(M);shading=mdims(M)≠2,backlight=1,args...)
end

Makie.wireframe(M::TensorField{B,<:Chain,3,<:GridBundle} where B;args...) = Makie.wireframe(boundarycomponents(M);args...)
Makie.wireframe!(M::TensorField{B,<:Chain,3,<:GridBundle} where B;args...) = Makie.wireframe!(boundarycomponents(M);args...)
function Makie.mesh(M::TensorField{B,<:Chain,3,<:GridBundle} where B;args...)
    Makie.mesh(boundarycomponents(M);args...)
end
function Makie.mesh!(M::TensorField{B,<:Chain,3,<:GridBundle} where B;args...)
    Makie.mesh!(boundarycomponents(M);args...)
end
function Makie.mesh(M::TensorField{B,<:AbstractReal,2,<:GridBundle} where B;args...)
    Makie.mesh(Makie.GeometryBasics.Mesh(base(M));color=vec(fiber(Real(M))),args...)
end
function Makie.mesh!(M::TensorField{B,<:AbstractReal,2,<:GridBundle} where B;args...)
    Makie.mesh!(Makie.GeometryBasis.Mesh(base(M));color=vec(fiber(Real(M))),args...)
end
function Makie.mesh(M::TensorField{B,<:Chain,2,<:GridBundle} where B,f::TensorField;args...)
    Makie.mesh(GridBundle(fiber(M));color=vec(fiber(Real(f))),args...)
end
function Makie.mesh!(M::TensorField{B,<:Chain,2,<:GridBundle} where B,f::TensorField;args...)
    Makie.mesh!(GridBundle(fiber(M));color=vec(fiber(Real(f))),args...)
end
Makie.mesh(M::TensorField,f::Function;args...) = ndims(M)≠2 ? Makie.mesh(boundarycomponents(M),f) : Makie.mesh(M,f(M);args...)
Makie.mesh!(M::TensorField,f::Function;args...) = ndims(M)≠2 ? Makie.mesh(boundarycomponents(M),f) : Makie.mesh!(M,f(M);args...)
Makie.mesh(M::TensorField{B,F,N,<:FaceBundle} where {B,F,N};args...) = Makie.mesh(interp(M);args...)
Makie.mesh!(M::TensorField{B,F,N,<:FaceBundle} where {B,F,N};args...) = Makie.mesh!(interp(M);args...)
Makie.mesh(t::ScalarMap;args...) = Makie.mesh(base(t);color=Real.(fiber(t)),args...)
Makie.mesh!(t::ScalarMap;args...) = Makie.mesh!(base(t);color=Real.(fiber(t)),args...)
function Makie.mesh(M::SimplexBundle;args...)
    if mdims(M) == 2
        sm = submesh(M)[:,1]
        out = Makie.lines(sm,args[:color])
        Makie.plot!(sm,args[:color])
        return out
    else
        Makie.mesh(submesh(M),Cartan.array(immersion(M));args...)
    end
end
function Makie.mesh!(M::SimplexBundle;args...)
    if mdims(M) == 2
        sm = submesh(M)[:,1]
        Makie.lines!(sm,args[:color])
        Makie.plot!(sm,args[:color])
    else
        Makie.mesh!(submesh(M),Cartan.array(immersion(M));args...)
    end
end

function Makie.surface(M::ScalarMap,f::Function=identity;args...)
    fM = f(M)
    col = isdiscontinuous(M) && !isdiscontinuous(fM) ? discontinuous(fM,base(M)) : fM
    Makie.mesh(hcat(submesh(base(M)),Real.(fiber(M))),Cartan.array(immersion(M));color=fiber(col),args...)
end
function Makie.surface!(M::ScalarMap,f::Function=identity;args...)
    fM = f(M)
    col = isdiscontinuous(M) && !isdiscontinuous(fM) ? discontinuous(fM,base(M)) : fM
    Makie.mesh!(hcat(submesh(base(M)),Real.(fiber(M))),Cartan.array(immersion(M));color=fiber(col),args...)
end
function Makie.surface(M::TensorField{B,<:AbstractReal,1,<:FaceBundle} where B,f::Function=identity;args...)
    Makie.surface(interp(M),f;args...)
end
function Makie.surface!(M::TensorField{B,<:AbstractReal,1,<:FaceBundle} where B,f::Function=identity;args...)
    Makie.surface!(interp(M),f;args...)
end

function Makie.surface(M::TensorField{B,<:Chain} where B,t::TensorField{B,<:AbstractReal} where B,f::Function=identity;args...)
    Makie.mesh(graph(M,t),f(t);args...)
end
function Makie.surface!(M::TensorField{B,<:Chain} where B,t::TensorField{B,<:AbstractReal} where B,f::Function;args...)
    Makie.mesh!(graph(M,t),f(t);args...)
end

end # module
