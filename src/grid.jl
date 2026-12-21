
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

export fiberproduct, fibersphere, fibersector
export centraldiff, centraldiff_slow, centraldiff_fast
export gradient, gradient_slow, gradient_fast, unitgradient
export gradient_back, gradient_forw, centraldiff_back, centraldiff_forw
export gradient_fft, gradient_rfft, integral_fft, integral_rfft
export gradient_impulse, gradient_impulse_fft, gradient_impulse_rfft
export integral_impulse, integral_impulse_fft, integral_impulse_rfft
export integral, integrate, ∫, convolve, hat, spike, heaviside
export integral_riesz, integrate_riesz, metricvolume, metricfiber

function _product(f::AbstractVector,g::AbstractVector,fun::Function)
    [fun(fiber(f)[i],fiber(g)[j]) for i ∈ OneTo(length(f)), j ∈ OneTo(length(g))]
end
function _product(f::AbstractVector,g::AbstractMatrix,fun::Function)
    siz = size(g)
    [fun(fiber(f)[i],fiber(g)[j,k]) for i ∈ OneTo(length(f)), j ∈ OneTo(siz[1]), k ∈ OneTo(siz[2])]
end
function _product(f::AbstractMatrix,g::AbstractVector,fun::Function)
    siz = size(f)
    [fun(fiber(f)[i,j],fiber(g)[k]) for i ∈ OneTo(siz[1]), j ∈ OneTo(siz[2]), k ∈ OneTo(length(g))]
end
function _product(f::AbstractVector,g::AbstractArray{T,3} where T,fun::Function)
    siz = size(g)
    [fun(fiber(f)[i],fiber(g)[j,k,l]) for i ∈ OneTo(length(f)), j ∈ OneTo(siz[1]), k ∈ OneTo(siz[2]), l ∈ OneTo(siz[3])]
end
function _product(f::AbstractArray{T,3} where T,g::AbstractVector,fun::Function)
    siz = size(f)
    [fun(fiber(f)[i,j,k],fiber(g)[l]) for i ∈ OneTo(siz[1]), j ∈ OneTo(siz[2]), k ∈ OneTo(siz[3]), l ∈ OneTo(length(g))]
end
function _product(f::AbstractVector,g::AbstractArray{T,4} where T,fun::Function)
    siz = size(g)
    [fun(fiber(f)[i],fiber(g)[j,k,l,m]) for i ∈ OneTo(length(f)), j ∈ OneTo(siz[1]), k ∈ OneTo(siz[2]), l ∈ OneTo(siz[3]), m ∈ OneTo(siz[4])]
end
function _product(f::AbstractArray{T,4} where T,g::AbstractVector,fun::Function)
    siz = size(f)
    [fun(fiber(f)[i,j,k,l],fiber(g)[m]) for i ∈ OneTo(siz[1]), j ∈ OneTo(siz[2]), k ∈ OneTo(siz[3]), l ∈ OneTo(siz[4]), m ∈ OneTo(length(g))]
end

function _product(f::AbstractMatrix,g::AbstractMatrix,fun::Function)
    siz1,siz2 = size(f),size(g)
    [fun(fiber(f)[i,j],fiber(g)[k,l]) for i ∈ OneTo(siz1[1]), j ∈ OneTo(siz1[2]), k ∈ OneTo(siz2[1]), l ∈ OneTo(siz2[2])]
end
function _product(f::AbstractMatrix,g::AbstractArray{T,3} where T,fun::Function)
    siz1,siz2 = size(f),size(g)
    [fun(fiber(f)[i,j],fiber(g)[k,l,m]) for i ∈ OneTo(siz1[1]), j ∈ OneTo(siz1[2]), k ∈ OneTo(siz2[1]), l ∈ OneTo(siz2[2]), m ∈ OneTo(siz2[3])]
end
function _product(f::AbstractArray{T,3} where T,g::AbstractMatrix,fun::Function)
    siz1,siz2 = size(f),size(g)
    [fun(fiber(f)[i,j,k],fiber(g)[l,m]) for i ∈ OneTo(siz1[1]), j ∈ OneTo(siz1[2]), k ∈ OneTo(siz1[3]), l ∈ OneTo(siz2[1]), m ∈ OneTo(siz2[2])]
end

function fiberproduct(f::TensorField,g::TensorField,fun::Function)
    TensorField(base(f)×base(g),_product(f,g,fun))
end
function fibersphere(f::TensorField,g::TensorField,fun::Function)
    TensorField(cross_sphere(base(f),base(g)),_product(f,g,fun))
end
function fibersector(f::TensorField,g::TensorField,fun::Function)
    TensorField(cross_sector(base(f),base(g)),_product(f,g,fun))
end

linterp(x,x1,x2,f1,f2) = f1 + (f2-f1)*(x-x1)/(x2-x1)
function bilinterp(x,y,x1,x2,y1,y2,f11,f21,f12,f22)
    f1 = linterp(x,x1,x2,f11,f21)
    f2 = linterp(x,x1,x2,f12,f22)
    linterp(y,y1,y2,f1,f2)
end
function trilinterp(x,y,z,x1,x2,y1,y2,z1,z2,f111,f211,f121,f221,f112,f212,f122,f222)
    f1 = bilinterp(x,y,x1,x2,y1,y2,f111,f211,f121,f221)
    f2 = bilinterp(x,y,x1,x2,y1,y2,f112,f212,f122,f222)
    linterp(z,z1,z2,f1,f2)
end
function quadlinterp(x,y,z,w,x1,x2,y1,y2,z1,z2,w1,w2,f1111,f2111,f1211,f2211,f1121,f2121,f1221,f2221,f1112,f2112,f1212,f2212,f1122,f2122,f1222,f2222)
    f1 = trilinterp(x,y,z,x1,x2,y1,y2,z1,z2,f1111,f2111,f1211,f2211,f1121,f2121,f1221,f2221)
    f2 = trilinterp(x,y,z,x1,x2,y1,y2,z1,z2,f1112,f2112,f1212,f2212,f1122,f2122,f1222,f2222)
    linterp(w,w1,w2,f1,f2)
end
function quintlinterp(x,y,z,w,v,x1,x2,y1,y2,z1,z2,w1,w2,v1,v2,f11111,f21111,f12111,f22111,f11211,f21211,f12211,f22211,f11121,f21121,f12121,f22121,f11221,f21221,f12221,f22221,f11112,f21112,f12112,f22112,f11212,f21212,f12212,f22212,f11122,f21122,f12122,f22122,f11222,f21222,f12222,f22222)
    f1 = quadlinterp(x,y,z,w,x1,x2,y1,y2,z1,z2,w1,w2,f11111,f21111,f12111,f22111,f11211,f21211,f12211,f22211,f11121,f21121,f12121,f22121,f11221,f21221,f12221,f22221)
    f2 = quadlinterp(x,y,z,w,x1,x2,y1,y2,z1,z2,w1,w2,f11112,f21112,f12112,f22112,f11212,f21212,f12212,f22212,f11122,f21122,f12122,f22122,f11222,f21222,f12222,f22222)
    linterp(v,v1,v2,f1,f2)
end

reposition_odd(p,x,t) = @inbounds (iseven(p) ? x[end]-x[1]+t : 2x[1]-t)
reposition_even(p,x,t) = @inbounds (isodd(p) ? x[1]-x[end]+t : 2x[end]-t)
@inline reposition(i1,i2,p1,p2,x,t) = i1 ? reposition_odd(p1,x,t) : i2 ? reposition_even(p2,x,t) : eltype(x)(t)

function searchpoints(p,t)
    i = searchsortedfirst(p,t)-1
    i01 = iszero(i)
    i01 && t==(@inbounds p[1]) ? (i+1,false) : (i,i01)
end

(m::TensorField)(s::Coordinate) = m(base(s))
(m::TensorField)(s::LocalTensor) = LocalTensor(base(s), m(fiber(s)))
(m::GridBundle{1})(t::Chain) = linterp(m,t)
(m::GridBundle{1})(t::AbstractFloat) = linterp(m,t)
(m::IntervalMap)(t::Chain) = linterp(m,t)
(m::IntervalMap)(t::AbstractFloat) = linterp(m,t)
function linterp(m,t)
    p,f,t1 = points(m),fiber(m),(@inbounds t[1])
    isnan(t1) && (return zero(fibertype(m))/0)
    i,i0 = searchpoints(p,t1)
    if !isopen(m)
        q = immersion(m)
        if iszero(i)
            if iszero(@inbounds q.r[1])
                return zero(fibertype(m))
            else
                return m(@inbounds reposition_odd(q.p[1],p,t1))
            end
        elseif i==length(p)
            if iszero(@inbounds q.r[2])
                return zero(fibertype(m))
            else
                return m(@inbounds reposition_even(q.p[2],p,t1))
            end
        end
    elseif iszero(i) || i==length(p)
        return zero(fibertype(m))
    end
    linterp(t1,p[i],p[i+1],f[i],f[i+1])
end
#=function (m::IntervalMap)(t::Vector,d=diff(m.cod)./diff(m.dom))
    [parametric(i,m,d) for i ∈ t]
end=#
function parametric(t,m,d=diff(fiber(m))./diff(points(m)))
    p = points(m)
    i,i0 = searchpoints(p,t)
    fiber(m)[i]+(t-p[i])*d[i]
end

(m::RectangleMap)(t::Real) = leaf(m,t)
leaf(m::RectangleMap,i::Int,j::Int=2) = isone(j) ? m[i,:] : m[:,i]
function leaf(m::RectangleMap,t::AbstractFloat,j::Int=2)
    Q,p = isone(j),points(m).v[j]
    x = points(m).v[j>1 ? 1 : 2]
    i,i0 = searchpoints(p,t)
    f1 = Q ? view(m.cod,i,:) : view(m.cod,:,i)
    f2 = Q ? view(m.cod,i+1,:) : view(m.cod,:,i+1)
    TensorField(x,linterp(t,p[i],p[i+1],f1,f2))
end

(m::HyperrectangleMap)(t::Real,j::Int=3) = leaf(m,t,j)
function leaf(m::HyperrectangleMap,i::Int,j::Int=3)
    isone(j) ? m[i,:,:] : j==2 ? m[:,i,:] : m[:,:,i]
end
function leaf(m::HyperrectangleMap,t::AbstractFloat,j::Int=3)
    Q,R,p = isone(j),j==2,points(m).v[j]
    x,y = points(m).v[j>1 ? 1 : 2],points(m).v[j>2 ? 2 : 3]
    i,i0 = searchpoints(p,t)
    f1 = Q ? view(m.cod,i,:,:) : R ? view(m.cod,:,i,:) : view(m.cod,:,:,i)
    f2 = Q ? view(m.cod,i+1,:,:) : R ? view(m.cod,:,i+1,:) : view(m.cod,:,:,i+1)
    TensorField(ProductSpace(x,y),linterp(t,p[i],p[i+1],f1,f2))
end
function leaf2(m::HyperrectangleMap,i::Int,j::Int,k::Int=3)
    isone(k) ? m[:,i,j] : k==2 ? m[i,:,j] : m[i,j,:]
end
function leaf2(m::HyperrectangleMap,t::AbstractFloat,s::AbstractFloat,k::Int=3)
    Q,R,p = isone(k),k==2,points(m).v[k]
    x,y = points(m).v[k>1 ? 1 : 2],points(m).v[k>2 ? 2 : 3]
    i,i0 = searchpoints(x,t)
    j,j0 = searchpoints(y,s)
    f11 = Q ? view(m.cod,:,i,j) : R ? view(m.cod,i,:,j) : view(m.cod,i,j,:)
    f21 = Q ? view(m.cod,:,i+1,j) : R ? view(m.cod,i+1,:,j) : view(m.cod,i+1,j,:)
    f12 = Q ? view(m.cod,:,i,j+1) : R ? view(m.cod,i,:,j+1) : view(m.cod,i,j+1,:)
    f22 = Q ? view(m.cod,:,i+1,j+1) : R ? view(m.cod,i+1,:,j+1) : view(m.cod,i+1,j+1,:)
    TensorField(p,bilinterp(t,s,x[i],x[i+1],y[j],y[j+1],f11,f21,f12,f22))
end

(m::TensorField{B,F,4,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F})(j::Int=4) = leaf(m,j)
function leaf(m::TensorField{B,F,4,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},i::Int,j::Int=4)
    isone(j) ? m[i,:,:,:] : j==2 ? m[:,i,:,:] : j==3 ? m[:,:,i,:] : m[:,:,:,i]
end
function leaf(m::TensorField{B,F,4,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},t::AbstractFloat,j::Int=4)
    Q,R,S,p = isone(j),j==2,j==3,points(m).v[j]
    x,y,z = points(m).v[j>1 ? 2 : 1],points(m).v[j>2 ? 2 : 3],points(m).v[j>3 ? 3 : 4]
    i,i0 = searchpoints(p,t)
    f1 = Q ? view(m.cod,i,:,:,:) : R ? view(m.cod,:,i,:,:) : S ? view(m.cod,:,:,i,:) : view(m.cod,:,:,:,i)
    f2 = Q ? view(m.cod,i+1,:,:,:) : R ? view(m.cod,:,i+1,:,:) : S ? view(m.cod,:,:,i+1,:) : view(m.cod,:,:,:,i+1)
    TensorField(ProductSpace(x,y,z),linterp(t,p[i],p[i+1],f1,f2))
end
function leaf3(m::TensorField{B,F,4,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},i::Int,j::Int,k::Int,l::Int=4)
    isone(l) ? m[:,i,j,k] : l==2 ? m[i,:,j,k] : l==3 ? m[i,j,:,k] : m[i,j,k,:]
end
function leaf3(m::TensorField{B,F,4,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},t::AbstractFloat,s::AbstractFloat,u::AbstractFloat,l::Int=4)
    Q,R,S,p = isone(l),l==2,l==3,points(m).v[l]
    x,y,z = points(m).v[l>1 ? 2 : 1],points(m).v[l>2 ? 2 : 3],points(m).v[l>3 ? 3 : 4]
    i,i0 = searchpoints(x,t)
    j,j0 = searchpoints(y,s)
    k,j0 = searchpoints(z,u)
    f111 = Q ? view(m.cod,:,i,j,k) : R ? view(m.cod,i,:,j,k) : S ? view(m.cod,i,j,:,k) : view(m.cod,i,j,k,:)
    f211 = Q ? view(m.cod,:,i+1,j,k) : R ? view(m.cod,i+1,:,j,k) : S ? view(m.cod,i+1,j,:,k) : view(m.cod,i+1,j,k,:)
    f121 = Q ? view(m.cod,:,i,j+1,k) : R ? view(m.cod,i,:,j+1,k) : S ? view(m.cod,i,j+1,:,k) : view(m.cod,i,j+1,k,:)
    f221 = Q ? view(m.cod,:,i+1,j+1,k) : R ? view(m.cod,i+1,:,j+1,k) : S ? view(m.cod,i+1,j+1,:,k) : view(m.cod,i+1,j+1,k,:)
    f112 = Q ? view(m.cod,:,i,j,k+1) : R ? view(m.cod,i,:,j,k+1) : S ? view(m.cod,i,j,:,k+1) : view(m.cod,i,j,k+1,:)
    f212 = Q ? view(m.cod,:,i+1,j,k+1) : R ? view(m.cod,i+1,:,j,k+1) : S ? view(m.cod,i+1,j,:,k+1) : view(m.cod,i+1,j,k+1,:)
    f122 = Q ? view(m.cod,:,i,j+1,k+1) : R ? view(m.cod,i,:,j+1,k+1) : S ? view(m.cod,i,j+1,:,k+1) : view(m.cod,i,j+1,k+1,:)
    f222 = Q ? view(m.cod,:,i+1,j+1,k+1) : R ? view(m.cod,i+1,:,j+1,k+1) : S ? view(m.cod,i+1,j+1,:,k+1) : view(m.cod,i+1,j+1,k+1,:)
    TensorField(p,bilinterp(t,s,u,x[i],x[i+1],y[j],y[j+1],z[k],z[k+1],f111,f211,f121,f221,f112,f212,f122,f222))
end

(m::TensorField{B,F,5,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F})(j::Int=5) = leaf(m,t,j)
function leaf(m::TensorField{B,F,5,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},i::Int,j::Int=5)
    isone(j) ? m[i,:,:,:,:] : j==2 ? m[:,i,:,:,:] : j==3 ? m[:,:,i,:,:] : j==4 ? m[:,:,:,i,:] : m[:,:,:,:,i]
end
function leaf(m::TensorField{B,F,5,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},t::AbstractFloat,j::Int=5)
    Q,R,S,T,p = isone(j),j==2,j==3,j==4,points(m).v[j]
    w,x,y,z = points(m).v[j>1 ? 2 : 1],points(m).v[j>2 ? 2 : 3],points(m).v[j>3 ? 3 : 4],points(m).v[j>4 ? 4 : 5]
    i,i0 = searchpoints(p,t)
    f1 = Q ? view(m.cod,i,:,:,:,:) : R ? view(m.cod,:,i,:,:,:) : S ? view(m.cod,:,:,i,:,:) : T ? view(m.cod,:,:,:,i,:) : view(m.cod,:,:,:,:,i)
    f2 = Q ? view(m.cod,i+1,:,:,:,:) : R ? view(m.cod,:,i+1,:,:,:) : S ? view(m.cod,:,:,i+1,:,:) : T ? view(m.cod,:,:,:,i+1,:) : view(m.cod,:,:,:,:,i+1)
    TensorField(ProductSpace(w,x,y,z),linterp(t,p[i],p[i+1],f1,f2))
end
function leaf4(m::TensorField{B,F,5,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},i::Int,j::Int,k::Int,l::Int,n::Int=5)
    isone(n) ? m[:,i,j,k,l] : n==2 ? m[i,:,j,k,l] : n==3 ? m[i,j,:,k,l] : n==4 ? m[i,j,k,:,l] : m[i,j,k,l,:]
end
function leaf4(m::TensorField{B,F,5,<:AbstractArray{<:Coordinate{<:Chain{V,1,<:Real} where V}}} where {B,F},t::AbstractFloat,s::AbstractFloat,u::AbstractFloat,v::AbstractFloat,n::Int=5)
    Q,R,S,T,p = isone(n),n==2,n==3,n==4,points(m).v[n]
    w,x,y,z = points(m).v[n>1 ? 2 : 1],points(m).v[n>2 ? 2 : 3],points(m).v[n>3 ? 3 : 4],points(m).v[n>4 ? 4 : 5]
    i,i0 = searchpoints(w,t)
    j,j0 = searchpoints(x,s)
    k,j0 = searchpoints(y,u)
    l,j0 = searchpoints(z,v)
    f1111 = Q ? view(m.cod,:,i,j,k,l) : R ? view(m.cod,i,:,j,k,l) : S ? view(m.cod,i,j,:,k,l) : T ? view(m.cod,i,j,k,:,l) : view(m.cod,i,j,k,l,:)
    f2111 = Q ? view(m.cod,:,i+1,j,k,l) : R ? view(m.cod,i+1,:,j,k,l) : S ? view(m.cod,i+1,j,:,k,l) : T ? view(m.cod,i+1,j,k,:,l) : view(m.cod,i+1,j,k,l,:)
    f1211 = Q ? view(m.cod,:,i,j+1,k,l) : R ? view(m.cod,i,:,j+1,k,l) : S ? view(m.cod,i,j+1,:,k,l) : T ? view(m.cod,i,j+1,k,:,l) : view(m.cod,i,j+1,k,l,:)
    f2211 = Q ? view(m.cod,:,i+1,j+1,k,l) : R ? view(m.cod,i+1,:,j+1,k,l) : S ? view(m.cod,i+1,j+1,:,k,l) : T ? view(m.cod,i+1,j+1,k,:,l) : view(m.cod,i+1,j+1,k,l,:)
    f1121 = Q ? view(m.cod,:,i,j,k+1,l) : R ? view(m.cod,i,:,j,k+1,l) : S ? view(m.cod,i,j,:,k+1,l) : T ? view(m.cod,i,j,k+1,:,l) : view(m.cod,i,j,k+1,l,:)
    f2121 = Q ? view(m.cod,:,i+1,j,k+1,l) : R ? view(m.cod,i+1,:,j,k+1,l) : S ? view(m.cod,i+1,j,:,k+1,l) : T ? view(m.cod,i+1,j,k+1,:,l) : view(m.cod,i+1,j,k+1,l,:)
    f1221 = Q ? view(m.cod,:,i,j+1,k+1,l) : R ? view(m.cod,i,:,j+1,k+1,l) : S ? view(m.cod,i,j+1,:,k+1,l) : T ? view(m.cod,i,j+1,k+1,:,l) : view(m.cod,i,j+1,k+1,l,:)
    f2221 = Q ? view(m.cod,:,i+1,j+1,k+1,l) : R ? view(m.cod,i+1,:,j+1,k+1,l) : S ? view(m.cod,i+1,j+1,:,k+1,l) : T ? view(m.cod,i+1,j+1,k+1,:,l) : view(m.cod,i+1,j+1,k+1,l,:)
    f1112 = Q ? view(m.cod,:,i,j,k,l+1) : R ? view(m.cod,i,:,j,k,l+1) : S ? view(m.cod,i,j,:,k,l+1) : T ? view(m.cod,i,j,k,:,l+1) : view(m.cod,i,j,k,l+1,:)
    f2112 = Q ? view(m.cod,:,i+1,j,k,l+1) : R ? view(m.cod,i+1,:,j,k,l+1) : S ? view(m.cod,i+1,j,:,k,l+1) : T ? view(m.cod,i+1,j,k,:,l+1) : view(m.cod,i+1,j,k,l+1,:)
    f1212 = Q ? view(m.cod,:,i,j+1,k,l+1) : R ? view(m.cod,i,:,j+1,k,l+1) : S ? view(m.cod,i,j+1,:,k,l+1) : T ? view(m.cod,i,j+1,k,:,l+1) : view(m.cod,i,j+1,k,l+1,:)
    f2212 = Q ? view(m.cod,:,i+1,j+1,k,l+1) : R ? view(m.cod,i+1,:,j+1,k,l+1) : S ? view(m.cod,i+1,j+1,:,k,l+1) : T ? view(m.cod,i+1,j+1,k,:,l+1) : view(m.cod,i+1,j+1,k,l+1,:)
    f1122 = Q ? view(m.cod,:,i,j,k+1,l+1) : R ? view(m.cod,i,:,j,k+1,l+1) : S ? view(m.cod,i,j,:,k+1,l+1) : T ? view(m.cod,i,j,k+1,:,l+1) : view(m.cod,i,j,k+1,l+1,:)
    f2122 = Q ? view(m.cod,:,i+1,j,k+1,l+1) : R ? view(m.cod,i+1,:,j,k+1,l+1) : S ? view(m.cod,i+1,j,:,k+1,l+1) : T ? view(m.cod,i+1,j,k+1,:,l+1) : view(m.cod,i+1,j,k+1,l+1,:)
    f1222 = Q ? view(m.cod,:,i,j+1,k+1,l+1) : R ? view(m.cod,i,:,j+1,k+1,l+1) : S ? view(m.cod,i,j+1,:,k+1,l+1) : T ? view(m.cod,i,j+1,k+1,:,l+1) : view(m.cod,i,j+1,k+1,l+1,:)
    f2222 = Q ? view(m.cod,:,i+1,j+1,k+1,l+1) : R ? view(m.cod,i+1,:,j+1,k+1,l+1) : S ? view(m.cod,i+1,j+1,:,k+1,l+1) : T ? view(m.cod,i+1,j+1,k+1,:,l+1) : view(m.cod,i+1,j+1,k+1,l+1,:)
    TensorField(p,bilinterp(t,s,u,v,w[i],w[i+1],x[j],x[j+1],y[k],y[k+1],z[l],z[l+1],f1111,f2111,f1211,f2211,f1121,f2121,f1221,f2221,f1112,f2112,f1212,f2212,f1122,f2122,f1222,f2222))
end

leaf(m::TensorField{B,F,2,<:FiberProductBundle} where {B,F},i::Int) = TensorField(base(m).s,fiber(m)[:,i])
(m::TensorField{B,F,2,<:FiberProductBundle} where {B,F})(t::Int) = leaf(m,t)
function (m::TensorField{B,F,2,<:FiberProductBundle} where {B,F})(t::Real)
    k = 2; p = base(m).g.v[1]
    i,i0 = searchpoints(p,t)
    TensorField(base(m).s,linterp(t,p[i],p[i+1],view(m.cod,:,i),view(m.cod,:,i+1)))
end

#(m::TensorField)(t::TensorField) = TensorField(base(t),m.(fiber(t)))
#(m::GridBundle)(t::TensorField) = GridBundle(PointArray(points(t),m.(fiber(t))),immersion(m))
(X::VectorField{B,F,N} where {B,F})(Y::VectorField{B,<:Chain{V,1,T,N} where {V,T},1} where B) where N = TensorField(base(Y),X.(fiber(Y)))
(m::GridBundle{N})(t::VectorField{B,<:Chain{V,1,T,N} where {V,T},1} where B) where N = TensorField(GridBundle(PointArray(points(t),m.(fiber(t))),immersion(t)),fiber(t))
#(m::GridBundle{N})(t::VectorField{B,<:Chain{V,1,T,N} where {V,T},1} where B) where N = GridBundle(PointArray(points(t),m.(fiber(t))),immersion(t))

(m::GridBundle{2})(t::Chain) = bilinterp(m,t)
(m::GridBundle{2})(x::AbstractFloat,y::AbstractFloat) = bilinterp(m,Chain(x,y))
(m::TensorField{B,F,N,<:RealSpace{2}} where {B,F,N})(t::Chain) = bilinterp(m,t)
(m::TensorField{B,F,N,<:RealSpace{2}} where {B,F,N})(t::Complex) = m(real(t),imag(t))
(m::TensorField{B,F,N,<:RealSpace{2}} where {B,F,N})(t::PseudoCouple) = m(Grassmann.realvalue(t),Grassmann.imagvalue(t))
(m::TensorField{B,F,N,<:RealSpace{2}} where {B,F,N})(x,y) = bilinterp(m,Chain(x,y))
function bilinterp(m,t::Chain{V,G,T,2} where {G,T}) where V
    x,y,f,t1,t2 = @inbounds (points(m).v[1],points(m).v[2],fiber(m),t[1],t[2])
    (isnan(t1) || isnan(t2)) && (return zero(fibertype(m))/0)
    (i,i01),(j,j01) = searchpoints(x,t1),searchpoints(y,t2)
    if !isopen(m)
        q = immersion(m)
        i02,iq1,iq2,j02,jq1,jq2 = @inbounds (
            i==length(x),iszero(q.r[1]),iszero(q.r[2]),
            j==length(y),iszero(q.r[3]),iszero(q.r[4]))
        if (i01 && iq1) || (i02 && iq2) || (j01 && jq1) || (j02 && jq2)
            return zero(fibertype(m))
        else
            i1,i2,j1,j2 = (i01 && !iq1,i02 && !iq2,j01 && !jq1,j02 && !jq2)
            if i1 || i2 || j1 || j2
                return m(Chain{V}(
                    (@inbounds reposition(i1,i2,q.p[1],q.p[2],x,t1)),
                    (@inbounds reposition(j1,j2,q.p[3],q.p[4],y,t2))))
            end
        end
    elseif i01 || j01 || i==length(x) || j==length(y)
        # elseif condition creates 1 allocation, as opposed to 0 ???
        return zero(fibertype(m))
    end
    #f1 = linterp(t[1],x[i],x[i+1],f[i,j],f[i+1,j])
    #f2 = linterp(t[1],x[i],x[i+1],f[i,j+1],f[i+1,j+1])
    #linterp(t[2],y[j],y[j+1],f1,f2)
    bilinterp(t1,t2,x[i],x[i+1],y[j],y[j+1],
        f[i,j],f[i+1,j],f[i,j+1],f[i+1,j+1])
end

(m::GridBundle{3})(t::Chain) = trilinterp(m,t)
(m::GridBundle{3})(x::AbstractFloat,y::AbstractFloat,z::AbstractFloat) = trilinterp(m,Chain(x,y,z))
(m::TensorField{B,F,N,<:RealSpace{3}} where {B,F,N})(t::Chain) = trilinterp(m,t)
(m::TensorField{B,F,N,<:RealSpace{3}} where {B,F,N})(x,y,z) = trilinterp(m,Chain(x,y,z))
function trilinterp(m,t::Chain{V,G,T,3} where {G,T}) where V
    x,y,z,f,t1,t2,t3 = @inbounds (points(m).v[1],points(m).v[2],points(m).v[3],fiber(m),t[1],t[2],t[3])
    (isnan(t1) || isnan(t2) || isnan(t3)) && (return zero(fibertype(m))/0)
    (i,i01),(j,j01),(k,k01) = (searchpoints(x,t1),searchpoints(y,t2),searchpoints(z,t3))
    if !isopen(m)
        q = immersion(m)
        i02,iq1,iq2,j02,jq1,jq2,k02,kq1,kq2 = @inbounds (
            i==length(x),iszero(q.r[1]),iszero(q.r[2]),
            j==length(y),iszero(q.r[3]),iszero(q.r[4]),
            k==length(z),iszero(q.r[5]),iszero(q.r[6]))
        if (i01 && iq1) || (i02 && iq2) || (j01 && jq1) || (j02 && jq2) || (k01 && kq1) || (k02 && kq2)
            return zero(fibertype(m))
        else
            i1,i2,j1,j2,k1,k2 = (
                i01 && !iq1,i02 && !iq2,
                j01 && !jq1,j02 && !jq2,
                k01 && !kq1,k02 && !kq2)
            if i1 || i2 || j1 || j2 || k1 || k2
                return m(Chain{V}(
                    (@inbounds reposition(i1,i2,q.p[1],q.p[2],x,t1)),
                    (@inbounds reposition(j1,j2,q.p[3],q.p[4],y,t2)),
                    (@inbounds reposition(k1,k2,q.p[5],q.p[6],z,t3))))
            end
        end
    elseif i01 || j01 || k01 || i==length(x) || j==length(y) || k==length(z)
        # elseif condition creates 1 allocation, as opposed to 0 ???
        return zero(fibertype(m))
    end
    #f1 = linterp(t[1],x[i],x[i+1],f[i,j,k],f[i+1,j,k])
    #f2 = linterp(t[1],x[i],x[i+1],f[i,j+1,k],f[i+1,j+1,k])
    #g1 = linterp(t[2],y[j],y[j+1],f1,f2)
    #f3 = linterp(t[1],x[i],x[i+1],f[i,j,k+1],f[i+1,j,k+1])
    #f4 = linterp(t[1],x[i],x[i+1],f[i,j+1,k+1],f[i+1,j+1,k+1])
    #g2 = linterp(t[2],y[j],y[j+1],f3,f4)
    #linterp(t[3],z[k],z[k+1],g1,g2)
    trilinterp(t1,t2,t3,x[i],x[i+1],y[j],y[j+1],z[k],z[k+1],
        f[i,j,k],f[i+1,j,k],f[i,j+1,k],f[i+1,j+1,k],
        f[i,j,k+1],f[i+1,j,k+1],f[i,j+1,k+1],f[i+1,j+1,k+1])
end

(m::GridBundle{4})(t::Chain) = quadlinterp(m,t)
(m::GridBundle{4})(x::AbstractFloat,y::AbstractFloat,z::AbstractFloat,w::AbstractFloat) = quadlinterp(m,Chain(x,y,z,w))
(m::TensorField{B,F,N,<:RealSpace{4}} where {B,F,N})(t::Chain) = quadlinterp(m,t)
(m::TensorField{B,F,N,<:RealSpace{4}} where {B,F,N})(x,y,z,w) = m(Chain(x,y,z,w))
function (m)(t::Chain{V,G,T,4} where {G,T}) where V
    x,y,z,w,f,t1,t2,t3,t4 = @inbounds (points(m).v[1],points(m).v[2],points(m).v[3],points(m).v[4],fiber(m),t[1],t[2],t[3],t[4])
    (isnan(t1) || isnan(t2) || isnan(t3) ||isnan(t4)) && (return zero(fibertype(m))/0)
    (i,i01),(j,j01),(k,k01),(l,l01) = (searchpoints(x,t1),searchpoints(y,t2),searchpoints(z,t3),searchpoints(w,t4))
    if !isopen(m)
        q = immersion(m)
        i02,iq1,iq2,j02,jq1,jq2,k02,kq1,kq2,l02,lq1,lq2 = @inbounds (
            i==length(x),iszero(q.r[1]),iszero(q.r[2]),
            j==length(y),iszero(q.r[3]),iszero(q.r[4]),
            k==length(z),iszero(q.r[5]),iszero(q.r[6]),
            l==length(w),iszero(q.r[7]),iszero(q.r[8]))
        if (i01 && iq1) || (i02 && iq2) || (j01 && jq1) || (j02 && jq2) || (k01 && kq1) || (k02 && kq2) || (l01 && lq1) || (l02 && lq2)
            return zero(fibertype(m))
        else
            i1,i2,j1,j2,k1,k2,l1,l2 = (
                i01 && !iq1,i02 && !iq2,
                j01 && !jq1,j02 && !jq2,
                k01 && !kq1,k02 && !kq2,
                l01 && !lq1,l02 && !lq2)
            if i1 || i2 || j1 || j2 || k1 || k2 || l1 || l2
                return m(Chain{V}(
                    (@inbounds reposition(i1,i2,q.p[1],q.p[2],x,t1)),
                    (@inbounds reposition(j1,j2,q.p[3],q.p[4],y,t2)),
                    (@inbounds reposition(k1,k2,q.p[5],q.p[6],z,t3)),
                    (@inbounds reposition(l1,l2,q.p[7],q.p[8],w,t4))))
            end
        end
    elseif i01 || j01 || k01 || l01 || i==length(x) || j==length(y) || k==length(z) || l==length(w)
        # elseif condition creates 1 allocation, as opposed to 0 ???
        return zero(fibertype(m))
    end
    #f1 = linterp(t[1],x[i],x[i+1],f[i,j,k,l],f[i+1,j,k,l])
    #f2 = linterp(t[1],x[i],x[i+1],f[i,j+1,k,l],f[i+1,j+1,k,l])
    #g1 = linterp(t[2],y[j],y[j+1],f1,f2)
    #f3 = linterp(t[1],x[i],x[i+1],f[i,j,k+1,l],f[i+1,j,k+1,l])
    #f4 = linterp(t[1],x[i],x[i+1],f[i,j+1,k+1,l],f[i+1,j+1,k+1,l])
    #g2 = linterp(t[2],y[j],y[j+1],f3,f4)
    #h1 = linterp(t[3],z[k],z[k+1],g1,g2)
    #f5 = linterp(t[1],x[i],x[i+1],f[i,j,k,l+1],f[i+1,j,k,l+1])
    #f6 = linterp(t[1],x[i],x[i+1],f[i,j+1,k,l+1],f[i+1,j+1,k,l+1])
    #g3 = linterp(t[2],y[j],y[j+1],f5,f6)
    #f7 = linterp(t[1],x[i],x[i+1],f[i,j,k+1,l+1],f[i+1,j,k+1,l+1])
    #f8 = linterp(t[1],x[i],x[i+1],f[i,j+1,k+1,l+1],f[i+1,j+1,k+1,l+1])
    #g4 = linterp(t[2],y[j],y[j+1],f7,f8)
    #h2 = linterp(t[3],z[k],z[k+1],g3,g4)
    #linterp(t[4],w[l],w[l+1],h1,h2)
    quadlinterp(t1,t2,t3,t4,x[i],x[i+1],y[j],y[j+1],z[k],z[k+1],w[l],w[l+1],
        f[i,j,k,l],f[i+1,j,k,l],f[i,j+1,k,l],f[i+1,j+1,k,l],
        f[i,j,k+1,l],f[i+1,j,k+1,l],f[i,j+1,k+1,l],f[i+1,j+1,k+1,l],
        f[i,j,k,l+1],f[i+1,j,k,l+1],f[i,j+1,k,l+1],f[i+1,j+1,k,l+1],
        f[i,j,k+1,l+1],f[i+1,j,k+1,l+1],f[i,j+1,k+1,l+1],f[i+1,j+1,k+1,l+1])
end

(m::GridBundle{5})(t::Chain) = quintlinterp(m,t)
(m::GridBundle{5})(x::AbstractFloat,y::AbstractFloat,z::AbstractFloat,w::AbstractFloat,v::AbstractFloat) = quintlinterp(m,Chain(x,y,z,w,v))
(m::TensorField{B,F,N,<:RealSpace{5}} where {B,F,N})(t::Chain) = quintlinterp(m,t)
(m::TensorField{B,F,N,<:RealSpace{5}} where {B,F,N})(x,y,z,w,v) = m(Chain(x,y,z,w,v))
function quintlinterp(m,t::Chain{V,G,T,5} where {G,T}) where V
    x,y,z,w,v,f,t1,t2,t3,t4,t5 = @inbounds (points(m).v[1],points(m).v[2],points(m).v[3],points(m).v[4],points(m).v[5],fiber(m),t[1],t[2],t[3],t[4],t[5])
    (isnan(t1) || isnan(t2) || isnan(t3) || isnan(t4) || isnan(t5)) && (return zero(fibertype(m))/0)
    (i,i01),(j,j01),(k,k01),(l,l01),(o,o01) = (searchpoints(x,t1),searchpoints(y,t2),searchpoints(z,t3),searchpoints(w,t4),searchpoints(v,t5))
    if !isopen(m)
        q = immersion(m)
        i02,iq1,iq2,j02,jq1,jq2,k02,kq1,kq2,l02,lq1,lq2,o02,oq1,oq2 = @inbounds (
            i==length(x),iszero(q.r[1]),iszero(q.r[2]),
            j==length(y),iszero(q.r[3]),iszero(q.r[4]),
            k==length(z),iszero(q.r[5]),iszero(q.r[6]),
            l==length(w),iszero(q.r[7]),iszero(q.r[8]),
            o==length(v),iszero(q.r[9]),iszero(q.r[10]))
        if (i01 && iq1) || (i02 && iq2) || (j01 && jq1) || (j02 && jq2) || (k01 && kq1) || (k02 && kq2) || (l01 && lq1) || (l02 && lq2) || (o01 && oq1) || (o02 && oq2)
            return zero(fibertype(m))
        else
            i1,i2,j1,j2,k1,k2,l1,l2,o1,o2 = (
                i01 && !iq1,i02 && !iq2,
                j01 && !jq1,j02 && !jq2,
                k01 && !kq1,k02 && !kq2,
                l01 && !lq1,l02 && !lq2,
                o01 && !oq1,o02 && !oq2)
            if i1 || i2 || j1 || j2 || k1 || k2 || l1 || l2 || o1 || o2
                return m(Chain{V}(
                    (@inbounds reposition(i1,i2,q.p[1],q.p[2],x,t1)),
                    (@inbounds reposition(j1,j2,q.p[3],q.p[4],y,t2)),
                    (@inbounds reposition(k1,k2,q.p[5],q.p[6],z,t3)),
                    (@inbounds reposition(l1,l2,q.p[7],q.p[8],w,t4)),
                    (@inbounds reposition(o1,o2,q.p[9],q.p[10],v,t5))))
            end
        end
    elseif i01 || j01 || k01 || l01 || o01 || i==length(x) || j==length(y) || k==length(z) || l==length(w) || o==length(v)
        # elseif condition creates 1 allocation, as opposed to 0 ???
        return zero(fibertype(m))
    end
    quintlinterp(t1,t2,t3,t4,t5,x[i],x[i+1],y[j],y[j+1],z[k],z[k+1],w[l],w[l+1],v[o],v[o+1],
        f[i,j,k,l,o],f[i+1,j,k,l,o],f[i,j+1,k,l,o],f[i+1,j+1,k,l,o],
        f[i,j,k+1,l,o],f[i+1,j,k+1,l,o],f[i,j+1,k+1,l,o],f[i+1,j+1,k+1,l,o],
        f[i,j,k,l+1,o],f[i+1,j,k,l+1,o],f[i,j+1,k,l+1,o],f[i+1,j+1,k,l+1,o],
        f[i,j,k+1,l+1,o],f[i+1,j,k+1,l+1,o],f[i,j+1,k+1,l+1,o],f[i+1,j+1,k+1,l+1,o],
        f[i,j,k,l,o+1],f[i+1,j,k,l,o+1],f[i,j+1,k,l,o+1],f[i+1,j+1,k,l,o+1],
        f[i,j,k+1,l,o+1],f[i+1,j,k+1,l,o+1],f[i,j+1,k+1,l,o+1],f[i+1,j+1,k+1,l,o+1],
        f[i,j,k,l+1,o+1],f[i+1,j,k,l+1,o+1],f[i,j+1,k,l+1,o+1],f[i+1,j+1,k,l+1,o+1],
        f[i,j,k+1,l+1,o+1],f[i+1,j,k+1,l+1,o+1],f[i,j+1,k+1,l+1,o+1],f[i+1,j+1,k+1,l+1,o+1])
end

select_hat(p,t,i) = abs(p[i]-t) < abs(p[i+1]-t) ? i : i+1
hat(x::Chain) = prod(hat.(value(x)))
hat(x::T) where T<:Real = iszero(x) ? one(T) : zero(T)
hat(x,t) = hat(x-t)
hat(x::Chain,t::Chain) = hat(x-t)
hat(x::Chain,t) = prod(hat.(value(x),t))
hat(t::TensorField,x...) = hat(base(t),x...)
hat(b::GridBundle,x::Chain) = hat(b,value(x)...)
function hat(b::GridBundle{1},x=0)
    p = points(b)
    i,i0 = searchpoints(p,x)
    out = zeros(length(p))
    if !(i0||i==length(p))
        out[select_hat(p,x,i)] = 1
    end
    return TensorField(b,out)
end
function hat(b::GridBundle{2},x=0,y=x)
    p = points(b)
    i,i0 = searchpoints(p.v[1],x)
    j,j0 = searchpoints(p.v[2],y)
    s = size(p)
    out = zeros(s)
    if !(i0||i==s[1]||j0||j==s[2])
        out[select_hat(p.v[1],x,i),select_hat(p.v[2],y,j)] = 1
    end
    return TensorField(b,out)
end
function hat(b::GridBundle{3},x=0,y=x,z=y)
    p = points(b)
    i,i0 = searchpoints(p.v[1],x)
    j,j0 = searchpoints(p.v[2],y)
    k,k0 = searchpoints(p.v[3],z)
    s = size(p)
    out = zeros(s)
    if !(i0||i==s[1]||j0||j==s[2]||k0||k==s[3])
        out[select_hat(p.v[1],x,i),select_hat(p.v[2],y,j),select_hat(p.v[3],z,k)] = 1
    end
    return TensorField(b,out)
end
function hat(b::GridBundle{4},x=0,y=x,z=y,w=z)
    p = points(b)
    i,i0 = searchpoints(p.v[1],x)
    j,j0 = searchpoints(p.v[2],y)
    k,k0 = searchpoints(p.v[3],z)
    m,m0 = searchpoints(p.v[4],w)
    s = size(p)
    out = zeros(s)
    if !(i0||i==s[1]||j0||j==s[2]||k0||k==s[3]||m0||m==s[4])
        out[select_hat(p.v[1],x,i),select_hat(p.v[2],y,j),select_hat(p.v[3],z,k),select_hat(p.v[4],w,m)] = 1
    end
    return TensorField(b,out)
end
function hat(b::GridBundle{5},x=0,y=x,z=y,w=z,v=w)
    p = points(b)
    i,i0 = searchpoints(p.v[1],x)
    j,j0 = searchpoints(p.v[2],y)
    k,k0 = searchpoints(p.v[3],z)
    m,m0 = searchpoints(p.v[4],w)
    n,n0 = searchpoints(p.v[5],v)
    s = size(p)
    out = zeros(s)
    if !(i0||i==s[1]||j0||j==s[2]||k0||k==s[3]||m0||m==s[4]||n0||n==s[5])
        out[select_hat(p.v[1],x,i),select_hat(p.v[2],y,j),select_hat(p.v[3],z,k),select_hat(p.v[4],w,m),select_hat(p.v[5],v,n)] = 1
    end
    return TensorField(b,out)
end
const spike = hat

hat(b::SimplexBundle) = hat(b,zero(pointtype(b)))
hat(b::SimplexBundle,x...) = hat(b,Chain{Manifold(b)}(1,x...))
function hat(b::SimplexBundle,x::Chain)
    out = TensorField(b,0)
    out[argmin(norm(TensorField(b)-x))] = 1
    return out
end

heaviside(x::Chain) = prod(heaviside.(value(x)))
heaviside(x::T) where T<:Real = x<0 ? zero(T) : one(T)
heaviside(x::LocalTensor) = LocalTensor(base(x),heaviside(fiber(x)))
heaviside(x::TensorField) = TensorField(base(x),heaviside.(fiber(x)))
heaviside(x,t) = heaviside(x-t)
heaviside(x::Chain,t::Chain) = heaviside(x-t)
heaviside(x::Chain,t) = prod(heaviside.(value(x),t))
heaviside(x::Chain,t...) = heaviside(x,Values(t))
heaviside(x::LocalTensor,t) = LocalTensor(base(x),heaviside(fiber(x),t))
heaviside(x::LocalTensor,t...) = heaviside(x,Values(t))
heaviside(x::TensorField,t) = TensorField(base(x),heaviside.(fiber(x),Ref(t)))
heaviside(x::TensorField,t...) = heaviside(x,Values(t))

# centraldiff

abstract type AbstractOperator end
abstract type AbstractDifference <: AbstractOperator end
struct CentralDifference{N,M} end
const ZeroDifference{N} = CentralDifference{N,0}
const FirstDifference{N} = CentralDifference{N,1}
const SecondDifference{N} = CentralDifference{N,2}
export AbstractDifference, CentralDifference
export ZeroDifference, FirstDifference, SecondDifference

LinearAlgebra.Diagonal(x,::Type{<:ZeroDifference}) = I(length(x))
LinearAlgebra.Tridiagonal(x,T::Type{<:ZeroDifference}) = Tridiagonal(Diagonal(x,T))
function LinearAlgebra.Tridiagonal(x,::Type{FirstDifference{-1}})
    dx = inv.(diff(points(x)))
    ndx = -dx
    Tridiagonal(ndx,pushfirst!(dx,-dx[1]),pushfirst!(zeros(length(x)-2),-ndx[1]))
end
function LinearAlgebra.Tridiagonal(x,::Type{FirstDifference{0}})
    dx = inv.(diff(points(x)))
    Tridiagonal(push!(zeros(length(x)-2),-dx[end]),push!(-dx,dx[end]),dx)
end
function LinearAlgebra.Tridiagonal(x,::Type{FirstDifference{1}})
    b = inv.(centraldiff_fast_points(x)[2:end-1])
    bc1 = inv(points(x)[2]-points(x)[1])
    bc2 = inv(points(x)[end]-points(x)[end-1])
    c = pushfirst!(copy(b),bc1)
    Tridiagonal(-push!(b,bc2),pushfirst!(push!(zeros(length(x)-2),bc2),-bc1),c)
end

function LinearAlgebra.Tridiagonal(x,::Type{SecondDifference{1}})
    dx = diff(points(x))
    dax = [2/(dx[i-1]+dx[i]) for i ∈ 2:length(dx)]
    C,B = dax./dx[1:end-1],dax./dx[2:end]
    dx1,dx2 = inv(dx[1]*dx[2]),inv(dx[end-1]*dx[end])
    CB = pushfirst!(push!(-(C+B),dx2),dx1)
    Tridiagonal(push!(C,-dx2),CB,pushfirst!(B,-dx1))
end

struct LinearCache{L,G,T<:AbstractVector{L},F} <: DenseVector{L}
    v::T
    g::Vector{G}
    f::F
end

LinearCache(v,f::Function) = LinearCache(v,f(v),f)
Base.size(t::LinearCache) = size(points(t))
Base.getindex(t::LinearCache,i::Integer) = points(t)[i]
Base.pointer(t::LinearCache) = points(t)
points(t::LinearCache) = t.v
linearcache(t::FiberBundle) = linearcache(points(t))
linearcache(t::ProductSpace) = linearcache.(split(t))
linearcache(t::LinearCache) = t.g

linearcache(t::FiberBundle,f) = linearcache(points(t),f)
linearcache(t::ProductSpace,f) = linearcache.(split(t),f)
linearcache(t::LinearCache{L,G,T,F1} where {L,G,T},f::F2) where {F1,F2} = F1==F2 ? t.g : linearcache(t.v,f)
linearcache(t::AbstractVector,f) = f(t)

haslinearcache(x) = false
haslinearcache(x::LinearCache) = true
haslinearcache(x::ProductSpace) = prod(haslinearcache.(split(x)))
haslinearcache(x::FiberBundle) = hastlinearcache(points(x))
haslinearcache(x,f) = false
haslinearcache(x::LinearCache{L,G,T,F1} where {L,G,T},f::F2) where {F1,F2} = F1==F2 ? true : haslinearcache(x.v,f)
haslinearcache(x::ProductSpace,f) = prod(haslinearcache.(split(x),f))
haslinearcache(x::FiberBundle,f) = haslinearcache(points(x),f)

centraldiffdiff(f,dt,l) = centraldiff(centraldiff(f,dt,l),dt,l)
centraldiffdiff(f,dt) = centraldiffdiff(f,dt,size(f))
centraldiff(f::AbstractVector,args...) = centraldiff_slow(f,args...)
centraldiff(f::AbstractArray,args...) = centraldiff_fast(f,args...)
centraldifffiber(f::AbstractVector,args...) = centraldiff_slow_fiber(f,args...)
centraldifffiber(f::AbstractArray,args...) = centraldiff_fast_fiber(f,args...)
centraldiffpoints(f::AbstractVector,args...) = centraldiff_slow_points(f,args...)
centraldiffpoints(f::AbstractArray,args...) = centraldiff_fast_points(f,args...)

gradient(f::IntervalMap,args...) = gradient_slow(f,args...)
gradient(f::TensorField{B,F,N,<:AbstractArray} where {B,F,N},args...) = gradient_fast(f,args...)
function unitgradient(f::TensorField,args...)
    t = gradient(f,args...)
    return t/abs(t)
end

imagunit(x::Type{Complex{T}}) where T = Complex(zero(T),one(T))
imagunit(x::Type{<:Couple{V,B} where V}) where B = B

derivative(f::TensorField,args...) = gradient(f,args...)
function derivative(f::TensorField{B,F,2} where B,g=gradient) where F<:AbstractComplex
    gf = g(f)
    i = imagunit(F)
    (getindex.(gf,1)+getindex.(gf,2)/i)/2
end

derivative_fast(f::TensorField,args...) = gradient_fast(f,args...)
derivative_fast(f::TensorField{B,F,2} where B,g=gradient_fast) where F<:AbstractComplex = derivative(f,g)
derivative_slow(f::TensorField,args...) = gradient_slow(f,args...)
derivative_slow(f::TensorField{B,F,2} where B,g=gradient_slow) where F<:AbstractComplex = derivative(f,g)

import Base: @nloops, @nref, @ncall

macro nthreads(N, itersym, rangeexpr, args...)
    _nthreads(N, itersym, rangeexpr, args...)
end
function _nthreads(N::Int, itersym::Symbol, arraysym::Symbol, args::Expr...)
    @gensym d
    _nthreads(N, itersym, :($d->Base.axes($arraysym, $d)), args...)
end
if VERSION<v"1.13"
    function _nthreads(N::Int, itersym::Symbol, rangeexpr::Expr, args::Expr...)
        ex = Base.Cartesian._nloops(N, itersym, rangeexpr, args...)
        Expr(:block,ex.args[1],Expr(:macrocall,Symbol("@threads"),nothing,ex.args[2]))
    end
else
    function _nthreads(N::Int, itersym::Symbol, rangeexpr::Expr, args::Expr...)
        ex = Base.Cartesian._nloops(N, itersym, true, rangeexpr, args...)
        Expr(:block,ex.args[1],Expr(:macrocall,Symbol("@threads"),nothing,ex.args[2]))
    end
end

for fun ∈ (:_slow,:_fast,:_forw,:_back)
    cd,grad = Symbol(:centraldiff,fun),Symbol(:gradient,fun)
    cdg,cdp,cdf = Symbol(cd,:_calc),Symbol(cd,:_points),Symbol(cd,:_fiber) 
    @eval begin
        $cdf(f,args...) = $cdg(GridBundle(PointArray(0,fiber(f)),immersion(f)),args...)
        $cdp(f::TensorField,args...) = $cdp(base(f),args...)
        $cdp(f::AbstractArray,args...) = $cdp(GridBundle(f),args...)
        function $cdp(f::GridBundle{N},args...) where N
            if haslinearcache(f,$cdp)
                linearcache(f,$cdp)
            else
                isone(N) ? $cdg(f,args...) : $cd(f,args...)
            end
        end
        function $cdp(f::GridBundle{Nf,<:Coordinate{P,<:InducedMetric} where P} where Nf,n::Val{N},args...) where N
            pts = points(f).v[N]
            isone(length(pts)) && (return 0pts)
            $cd(pts,subtopology(immersion(f),n),args...)
        end
        #=function $cdp(f::TensorField{B,F,Nf,<:RealSpace{Nf,P,<:InducedMetric} where P} where {B,F,Nf},n::Val{N},args...) where N
            pts = points(f).v[N]
            isone(length(pts)) && (return 0f)
            $cd(pts,subtopology(immersion(f),n),args...)
        end=#
        function $grad(f::IntervalMap,d::AbstractVector=$cdp(f))
            TensorField(base(f), $cdf(f,d))
        end
        function $grad(f::TensorField{B,F,N,<:AbstractArray} where {B,F,N},d::AbstractArray=$cdp(f))
            TensorField(base(f), $cdf(f,d))
        end
        function $grad(f::IntervalMap,::Val{1},d::AbstractVector=$cdp(f))
            TensorField(base(f), $cdf(f,d))
        end
        function $grad(f::TensorField{B,F,Nf,<:RealSpace{Nf,P,<:InducedMetric} where P} where {B,F,Nf},n::Val{N},d::AbstractArray=$cdp(f,n)) where N
            TensorField(base(f), $cdf(f,n,d))
        end
        function $grad(f::TensorField{B,F,Nf,<:RealSpace} where {B,F,Nf},n::Val{N},d::AbstractArray=$cdp(f,n)) where N
            l = size(points(f))
            dg = sqrt.(getindex.(metricextensor(f),N+1,N+1))
            @threads for i ∈ l[1]; for j ∈ l[2]
                dg[i,j] *= d[isone(N) ? i : j]
            end end
            TensorField(base(f), $cdf(f,n,dg))
        end
        function $grad(f::TensorField,n::Val{N},d::AbstractArray=$cdp(f,n)) where N
            isone(length(points(f).v[N])) && (return 0f)
            TensorField(base(f), $cdf(f,n,d))
        end
        $grad(f::TensorField,n::Int,args...) = $grad(f,Val(n),args...)
        $cd(f::AbstractArray,args...) = $cdg(GridBundle(PointArray(0,f)),args...)
        $cd(f::AbstractArray,q::QuotientTopology,args...) = $cdg(GridBundle(PointArray(0,f),q),args...)
        $cd(f::RealRegion) = ProductSpace($cd.(f.v))
        $cd(f::GridBundle{N,Coordinate{P,G},<:PointArray{P,G,N,<:RealRegion,<:Global{N,<:InducedMetric}},<:ProductTopology}) where {N,P,G} = ProductSpace($cd.(points(f).v))
        $cd(f::GridBundle{N,Coordinate{P,G},<:PointArray{P,G,N,<:RealRegion,<:Global{N,<:InducedMetric}},<:OpenTopology}) where {N,P,G} = ProductSpace($cd.(points(f).v))
        $cd(f::GridBundle{N,Coordinate{P,G},<:PointArray{P,G,N,<:RealRegion,<:Global{N,<:InducedMetric}}}) where {N,P,G} = sum.(value.($cdg(f)))
        #$cd(f::GridBundle{N,Coordinate{P,G},<:PointArray{P,G,N,<:RealRegion},<:ProductTopology}) where {N,P,G} = applymetric.($cd(points(f)),metricextensor(f))
        $cd(f::GridBundle{N,Coordinate{P,G},<:PointArray{P,G,N,<:RealRegion},<:OpenTopology}) where {N,P,G} = applymetric.($cd(points(f)),metricextensor(f))
        $cd(f::GridBundle{N,Coordinate{P,G},<:PointArray{P,G,N,<:RealRegion}}) where {N,P,G} = applymetric.(sum.(value.($cdg(f))),metricextensor(f))
        $cd(f::AbstractRange,q::OpenTopology,s::Tuple=size(f)) = $cd(f,s)
        function $cd(f::AbstractRange,q::QuotientTopology,s::Tuple=size(f))
            d = Vector{eltype(f)}(undef,s[1])
            @threads for i ∈ OneTo(s[1])
                d[i] = $cdg(i,q,step(f),s[1])
            end
            return d
        end
        function $cd(f::AbstractRange,s::Tuple=size(f))
            d = Vector{eltype(f)}(undef,s[1])
            @threads for i ∈ OneTo(s[1])
                d[i] = $cdg(i,step(f),s[1])
            end
            return d
        end
        function $cd(dt::Real,s::Tuple)
            d = Vector{Float64}(undef,s[1])
            @threads for i ∈ OneTo(s[1])
                d[i] = $cdg(i,dt,s[1])
            end
            return d
        end
        function $cdg(f::GridBundle{1},dt::Real,s::Tuple=size(f))
            d = similar(points(f))
            @threads for i ∈ OneTo(s[1])
                d[i] = $cdg(f,s,i)/$cdg(i,dt,l)
            end
            return d
        end
        function $cdg(f::GridBundle{1},dt::DenseVector,s::Tuple=size(f))
            d = similar(points(f))
            @threads for i ∈ OneTo(s[1])
                d[i] = $cdg(f,s,i)/dt[i]
            end
            return d
        end
        function $cdg(f::GridBundle{1},s::Tuple=size(f))
            d = similar(points(f))
            @threads for i ∈ OneTo(s[1])
                d[i] = $cdg(f,s,i)
            end
            return d
        end
        $cdg(f::GridBundle{1},s::Tuple,i::Int) = $cdg(f,s[1],Val(1),i)
        @generated function $cdg(f::GridBundle{N},s::Tuple,i::Vararg{Int}) where N
            :(Chain($([:($$cdg(f,s[$n],Val($n),i...)) for n ∈ list(1,N)]...)))
        end
    end
    for N ∈ list(2,5)
        @eval begin
            function $cdg(f::GridBundle{$N},dt::AbstractArray{T,$N} where T,s::Tuple=size(f))
                d = Array{Chain{Submanifold($N),1,pointtype(f),$N},$N}(undef,s...)
                @nthreads $N i d begin
                    (@nref $N d i) = Chain((@ncall $N $cdg f s i).v./(@nref $N dt i).v)
                end
                return d
            end
            function $cdg(f::GridBundle{$N},s::Tuple=size(f))
                d = Array{Chain{Submanifold($N),1,pointtype(f),$N},$N}(undef,s...)
                @nthreads $N i d begin
                    (@nref $N d i) = (@ncall $N $cdg f s i)
                end
                return d
            end
            function $cdg(f::GridBundle{$N},n::Val{M},dt::AbstractMatrix,s::Tuple=size(f)) where M
                d = Array{pointtype(f),$N}(undef,s...)
                sM = @inbounds s[M]
                @nthreads $N i d begin
                    (@nref $N d i) = (@ncall $N $cdg f sM n i)/(@nref $N dt i)
                end
                return d
            end
            function $cdg(f::GridBundle{$N},n::Val{M},s::Tuple=size(f)) where M
                d = Array{pointtype(f),$N}(undef,s...)
                sM = @inbounds s[M]
                @nthreads $N i d begin
                    (@nref $N d i) = (@ncall $N $cdg f sM n i)
                end
                return d
            end
        end
        for M ∈ list(1,N)
            @eval function $cdg(f::GridBundle{$N},n::Val{$M},dt::AbstractVector,s::Tuple=size(f))
                d = Array{pointtype(f),$N}(undef,s...)
                sM = @inbounds s[$M]
                @nthreads $N i d begin
                    (@nref $N d i) = (@ncall $N $cdg f sM n i)/dt[$(Symbol(:i_,M))]
                end
                return d
            end
        end
    end
end

FirstDifference{-1}(x::LinearCache{L,G,T,typeof(centraldiff_forw_points)} where {L,G,T}) = x
FirstDifference{0}(x::LinearCache{L,G,T,typeof(centraldiff_back_points)} where {L,G,T}) = x

haslinearcache(x::LinearCache{L,G,T,typeof(centraldiff_forw_points)} where {L,G,T},f::typeof(centraldiff_back_points)) = true
haslinearcache(x::LinearCache{L,G,T,typeof(centraldiff_back_points)} where {L,G,T},f::typeof(centraldiff_forw_points)) = true

linearcache(x::LinearCache{L,G,T,typeof(centraldiff_forw_points)} where {L,G,T},f::typeof(centraldiff_back_points)) = linearcache(x,centraldiff_forw_points)
linearcache(x::LinearCache{L,G,T,typeof(centraldiff_back_points)} where {L,G,T},f::typeof(centraldiff_forw_points)) = linearcache(x,centraldiff_back_points)

applymetric(f::Chain{V,G},g::DiagonalOperator{W,<:Multivector} where W) where {V,G} = Chain{V,G}(value(f)./sqrt.(value(value(g)(Val(G)))))
applymetric(f::Chain{V,G},g::DiagonalOperator{W,<:Chain} where W) where {V,G} = Chain{V,G}(value(f)./sqrt.(value(value(g))))
applymetric(f::Chain{V,G},g::Outermorphism) where {V,G} = applymetric(f,(@inbounds value(g)[1]))
applymetric(f::Chain{V,G},g::Endomorphism{W,<:Simplex} where W) where {V,G} = applymetric(f,value(g))
@generated function applymetric(x::Chain{V,G,T,N} where {G,T},g::Simplex) where {V,N}
    Expr(:call,:(Chain{V}),[:(x[$k]/sqrt(g[$k,$k])) for k ∈ list(1,N)]...)
end

function centraldiff_calc(::FirstDifference{3},f::GridBundle,l::Int,n::Val{N},i::Vararg{Int}) where N #l=size(f)[N]
    centraldiff_slow_calc(f,l,n,i...)
end
function centraldiff_calc(::FirstDifference{3},i::Int,dt::Real,d1::Real,d2::Real,l::Int)
    centraldiff_slow_calc(i,dt,d1,d2,l)
end

function centraldiff_slow_calc(f::GridBundle{M,T,PA,<:OpenTopology} where {M,T,PA},l::Int,n::Val{N},i::Vararg{Int}) where N #l=size(f)[N]
    if isone(i[N])
        18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
    elseif i[N]==l
        11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
    elseif i[N]==2
        6f[1,n,i...]-f[2,n,i...]-3points(f)[i...]-2f[-1,n,i...]
    elseif i[N]==l-1
        3points(f)[i...]-6f[-1,n,i...]+f[-2,n,i...]+2f[1,n,i...]
    else
        f[-2,n,i...]+8(f[1,n,i...]-f[-1,n,i...])-f[2,n,i...]
    end
end
function centraldiff_slow_calc(f::GridBundle,l::Int,n::Val{N},i::Vararg{Int}) where N #l=size(f)[N]
    if isone(i[N])
        r = immersion(f).r[2N-1]
        if iszero(r)
            18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
        elseif immersion(f).p[r]≠2N-1
            f[-2,n,i...]+7(f[0,n,i...]-points(f)[i...])+8(f[1,n,i...]-f[-1,n,i...])-f[2,n,i...]
        else
            (-f[-2,n,i...])+7(-f[0,n,i...]-points(f)[i...])+8(f[1,n,i...]+f[-1,n,i...])-f[2,n,i...]
        end
    elseif i[N]==l
        r = immersion(f).r[2N]
        if iszero(r)
            11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
        elseif immersion(f).p[r]≠2N
            f[-2,n,i...]+8(f[1,n,i...]-f[-1,n,i...])+7(points(f)[i...]-f[0,n,i...])-f[2,n,i...]
        else
            f[-2,n,i...]+8(-f[1,n,i...]-f[-1,n,i...])+7(points(f)[i...]-f[0,n,i...])+f[2,n,i...]
        end
    elseif i[N]==2
        r = immersion(f).r[2N-1]
        if iszero(r)
            6f[1,n,i...]-f[2,n,i...]-3points(f)[i...]-2f[-1,n,i...]
        elseif immersion(f).p[r]≠2N-1
            f[-2,n,i...]-f[-1,n,i...]+8f[1,n,i...]-7getpoint(f,-1,n,i...)-f[2,n,i...]
        else
            (-f[-2,n,i...])+f[-1,n,i...]+8f[1,n,i...]-7getpoint(f,-1,n,i...)-f[2,n,i...]
        end
    elseif i[N]==l-1
        r = immersion(f).r[2N]
        if iszero(r)
            3points(f)[i...]-6f[-1,n,i...]+f[-2,n,i...]+2f[1,n,i...]
        elseif immersion(f).p[r]≠2N
            f[-2,n,i...]+7getpoint(f,1,n,i...)-8f[-1,n,i...]+f[1,n,i...]-f[2,n,i...]
        else
            f[-2,n,i...]+7getpoint(f,1,n,i...)-8f[-1,n,i...]-f[1,n,i...]+f[2,n,i...]
        end
    else
        getpoint(f,-2,n,i...)+8(getpoint(f,1,n,i...)-getpoint(f,-1,n,i...))-getpoint(f,2,n,i...)
    end
end

function centraldiff_slow_calc(i::Int,dt::Real,d1::Real,d2::Real,l::Int)
    if isone(i) # 8*(d1+d2)-(d0+d1+d2+d3)
        6(dt+d1) # (8-2)*(d1+d2)
    elseif i==l
        6(dt+d2) # (8-2)*(d1+d2)
    elseif i==2
        13dt-d1 # 8*2d1-3d1-d2
    elseif i==l-1
        13dt-d2 # 8*2d1-3d1-d2
    else
        12dt # (8-2)*2dt
    end
end
function centraldiff_slow_calc(::Val{1},i::Int,dt::Real,d1::Real,l::Int)
    if isone(i)
        6(dt+d1) # (8-2)*(dt+d1)
    elseif i==l
        6dt
    elseif i==2
        13dt-d1 # 8*2dt-3dt-d1
    elseif i==l-1
        6dt
    else
        12dt # (8-2)*2dt
    end
end
function centraldiff_slow_calc(::Val{2},i::Int,dt::Real,d2::Real,l::Int)
    if isone(i)
        6dt
    elseif i==l
        6(dt+d2) # (8-2)*(dt+d2)
    elseif i==2
        6dt
    elseif i==l-1
        13dt-d2 # 8*2dt-3dt-d2
    else
        12dt # (8-2)*2dt
    end
end
function centraldiff_slow_calc(i::Int,dt::Real,l::Int)
    if i∈(1,2,l-1,l)
        6dt # (8-2)*dt
    else
        12dt # (8-2)*2dt
    end
end
function centraldiff_slow_calc(i::Int,q::QuotientTopology,dt::Real,l::Int)
    if (i∈(1,2) && iszero(q.r[1])) || (i∈(l-1,l) && iszero(q.r[2]))
        6dt # (8-2)*dt
    else
        12dt # (8-2)*2dt
    end
end

function centraldiff_calc(::FirstDifference{2},f::GridBundle,l::Int,n::Val{N},i::Vararg{Int}) where N
    centraldiff_fast_calc(f,l,n,i...)
end
centraldiff_calc(::FirstDifference{2},i::Int,dt::Real,d1::Real,d2::Real,l::Int) = centraldiff_fast_calc(i,dt,d1,d2,l)
centraldiff_calc(::FirstDifference{2},val::Val,i::Int,d1::Real,d2::Real,l::Int) = centraldiff_fast_calc(val,i,d1,d2,l)
centraldiff_calc(::FirstDifference{2},i::Int,dt::Real,l::Int) = centraldiff_fast_calc(i,dt,l)
function centraldiff_calc(::FirstDifference{2},i::Int,q::QuotientTopology,dt::Real,l::Int)
    centraldiff_fast_calc(i,q,dt,l)
end

function centraldiff_back_calc(f::GridBundle{M,T,PA,<:OpenTopology} where {M,T,PA},l::Int,n::Val{N},i::Vararg{Int}) where N #l=size(f)[N]
    if isone(i[N])
        18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
    elseif i[N]==l
        11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
    else
        points(f)[i...]-f[-1,n,i...]
    end
end
function centraldiff_back_calc(f::GridBundle,l::Int,n::Val{N},i::Vararg{Int}) where N
    if isone(i[N])
        r = immersion(f).r[2N-1]
        if iszero(r)
            18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
        elseif immersion(f).p[r]≠2N-1
            f[0,n,i...]-f[-1,n,i...]
        else # mirror
            points(f)[i...]-f[1,n,i...]
        end
    elseif i[N]==l
        r = immersion(f).r[2N]
        if iszero(r)
            11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
        elseif immersion(f).p[r]≠2N
            points(f)[i...]-f[-1,n,i...]
        else # mirror
            points(f)[i...]-f[-1,n,i...]
        end
    else
        points(f)[i...]-getpoint(f,-1,n,i...)
    end
end

centraldiff_back_calc(i::Int,dt::Real,d1::Real,d2::Real,l::Int) = isone(i) ? dt+d1 : i==l ? dt+d2 : dt
centraldiff_back_calc(::Val{1},i::Int,d1::Real,d2::Real,l::Int) = isone(i) ? d1+d2 : dt
centraldiff_back_calc(::Val{2},i::Int,d1::Real,d2::Real,l::Int) = i==l ? d1+d2 : dt
centraldiff_back_calc(i::Int,dt::Real,l::Int) = i∈(1,l) ? 6dt : dt
#centraldiff_back_calc(i::Int,dt::Real,l::Int) = dt
function centraldiff_back_calc(i::Int,q::QuotientTopology,dt::Real,l::Int)
    if (isone(i) && iszero(q.r[1])) || (i==l && iszero(q.r[2]))
        6dt
    else
        dt
    end
end

function centraldiff_forw_calc(f::GridBundle{M,T,PA,<:OpenTopology} where {M,T,PA},l::Int,n::Val{N},i::Vararg{Int}) where N #l=size(f)[N]
    if isone(i[N])
        18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
    elseif i[N]==l
        11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
    else
        f[1,n,i...]-points(f)[i...]
    end
end
function centraldiff_forw_calc(f::GridBundle,l::Int,n::Val{N},i::Vararg{Int}) where N
    if isone(i[N])
        r = immersion(f).r[2N-1]
        if iszero(r)
            18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
        elseif immersion(f).p[r]≠2N-1
            f[1,n,i...]-points(f)[i...]
        else # mirror
            f[1,n,i...]-points(f)[i...]
        end
    elseif i[N]==l
        r = immersion(f).r[2N]
        if iszero(r)
            11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
        elseif immersion(f).p[r]≠2N
            f[1,n,i...]-f[0,n,i...]
        else # mirror
            f[-1,n,i...]-points(f)[i...]
        end
    else
        getpoint(f,1,n,i...)-points(f)[i...]
    end
end

centraldiff_forw_calc(i::Int,dt::Real,d1::Real,d2::Real,l::Int) = isone(i) ? dt+d1 : i==l ? dt+d2 : dt
centraldiff_forw_calc(::Val{1},i::Int,d1::Real,d2::Real,l::Int) = isone(i) ? d1+d2 : dt
centraldiff_forw_calc(::Val{2},i::Int,d1::Real,d2::Real,l::Int) = i==l ? d1+d2 : dt
centraldiff_forw_calc(i::Int,dt::Real,l::Int) = i∈(1,l) ? 6dt : dt
#centraldiff_forw_calc(i::Int,dt::Real,l::Int) = dt
function centraldiff_forw_calc(i::Int,q::QuotientTopology,dt::Real,l::Int)
    if (isone(i) && iszero(q.r[1])) || (i==l && iszero(q.r[2]))
        6dt
    else
        dt
    end
end

function centraldiff_fast_calc(f::GridBundle{M,T,PA,<:OpenTopology} where {M,T,PA},l::Int,n::Val{N},i::Vararg{Int}) where N
    if isone(i[N]) # 4f[1,k,i...]-f[2,k,i...]-3f.v[i...]
        18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
    elseif i[N]==l # 3f.v[i...]-4f[-1,k,i...]+f[-2,k,i...]
        11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
    else
        f[1,n,i...]-f[-1,n,i...]
    end
end
function centraldiff_fast_calc(f::GridBundle,l::Int,n::Val{N},i::Vararg{Int}) where N
    if isone(i[N])
        r = immersion(f).r[2N-1]
        if iszero(r)
            18f[1,n,i...]-9f[2,n,i...]+2f[3,n,i...]-11points(f)[i...]
        elseif immersion(f).p[r]≠2N-1
            (f[1,n,i...]-points(f)[i...])+(f[0,n,i...]-f[-1,n,i...])
        else # mirror
            (f[1,n,i...]-points(f)[i...])-(f[0,n,i...]-f[-1,n,i...])
        end
    elseif i[N]==l
        r = immersion(f).r[2N]
        if iszero(r)
            11points(f)[i...]-18f[-1,n,i...]+9f[-2,n,i...]-2f[-3,n,i...]
        elseif immersion(f).p[r]≠2N
            (f[1,n,i...]-f[0,n,i...])+(points(f)[i...]-f[-1,n,i...])
        else # mirror
            (f[0,n,i...]-f[1,n,i...])+(points(f)[i...]-f[-1,n,i...])
        end
    else
        getpoint(f,1,n,i...)-getpoint(f,-1,n,i...)
    end
end

centraldiff_fast_calc(i::Int,dt::Real,d1::Real,d2::Real,l::Int) = isone(i) ? dt+d1 : i==l ? dt+d2 : 2dt
centraldiff_fast_calc(::Val{1},i::Int,d1::Real,d2::Real,l::Int) = isone(i) ? d1+d2 : 2dt
centraldiff_fast_calc(::Val{2},i::Int,d1::Real,d2::Real,l::Int) = i==l ? d1+d2 : 2dt
centraldiff_fast_calc(i::Int,dt::Real,l::Int) = i∈(1,l) ? 6dt : 2dt
#centraldiff_fast_calc(i::Int,dt::Real,l::Int) = 2dt
function centraldiff_fast_calc(i::Int,q::QuotientTopology,dt::Real,l::Int)
    if (isone(i) && iszero(q.r[1])) || (i==l && iszero(q.r[2]))
        6dt
    else
        2dt
    end
end

qnumber(n,q) = (q^n-1)/(q-1)
qfactorial(n,q) = prod(cumsum([q^k for k ∈ 0:n-1]))
qbinomial(n,k,q) = qfactorial(n,q)/(qfactorial(n-k,q)*qfactorial(k,q))

richardson(k) = [(-1)^(j+k)*2^(j*(1+j))*qbinomial(k,j,4)/prod([4^n-1 for n ∈ 1:k]) for j ∈ k:-1:0]

# parallelization

select1(n,j,k=:k,f=:f) = :($f[$([i≠j ? :(:) : k for i ∈ 1:n]...)])
select2(n,j,k=:k,f=:f) = :($f[$([i≠j ? :(:) : k for i ∈ 1:n if i≠j]...)])
psum(A,j) = psum(A,Val(j))
pcumsum(A,j) = pcumsum(A,Val(j))
for N ∈ list(2,5)
    for J ∈ list(1,N)
        @eval function psum(A::AbstractArray{T,$N} where T,::Val{$J})
            S = similar(A);
            @threads for k in axes(A,$J)
                @views sum!($(select1(N,J,:k,:S)),$(select1(N,J,:k,:A)),dims=$J)
            end
            return S
        end
        @eval function pcumsum(A::AbstractArray{T,$N} where T,::Val{$J})
            S = similar(A);
            @threads for k in axes(A,$J)
                @views cumsum!($(select1(N,J,:k,:S)),$(select1(N,J,:k,:A)),dims=$J)
            end
            return S
        end
    end
end


# trapezoid # ⎎, ∇

export LinearCache, linearcache, haslinearcache, rieszweights, ChebyshevQuadrature, ClenshawCurtis
export TrapezoidQuadrature, integral_trapz, integrate_trapz
export integrate_haar, GaussLegendre, clenshawcurtis, gausslegendre
export integrate_chebyshev, integrate_clenshawcurtis, integrate_gausslegendre
export integral_chebyshev, integral_clenshawcurtis, integral_gausslegendre

rieszweights(t::AbstractVector) = trapzweights(t)
rieszweights(t) = linearcache(t)

gausslegendre(t::AbstractVector) = linearcache(GaussLegendre(t))
function GaussLegendre(N::Int)
    β = 0.5./sqrt.(1.0.-(2*(1:N-1)).^-2)
    T = spdiagm(1=>β,-1=>β)
    E,V = eigen(Matrix(T))
    LinearCache(E,2V[1,:].^2,gausslegendre)
end
function GaussLegendre(x::AbstractVector)
    c = GaussLegendre(length(x))
    scale = (x[end]-x[1])/2
    E = (c.+1)*scale.+x[1]
    LinearCache(E,rieszweights(c)*scale,gausslegendre)
end

trapzweights(t::AbstractRange) = trapzweights(length(t),step(t))
function trapzweights(n::Int,h::Real)
    w = h*ones(n)
    w[1] /= 2
    w[end] /= 2
    return w
end
function trapzweights(f::AbstractVector)
    d = diff(points(f))/2
    pushfirst!(d,0)
    d[1:end-1] += d[2:end]
    return d
end

for (Fun,fun) ∈ ((:(FirstDifference{-1}),:centraldiff_back_points),(:(FirstDifference{0}),:centraldiff_forw_points),(:(FirstDifference{1}),:centraldiff_fast_points),(:(FirstDifference{2}),:centraldiff_slow_points),
        (:GaussLegendre,:gausslegendre),(:ChebyshevQuadrature,:ChebyshevVector),(:ClenshawCurtis,:clenshawcurtis),(:TrapezoidQuadrature,:trapzweights))
    @eval begin
        $Fun(t::PointArray{P,<:InducedMetric} where P) = PointArray($Fun(points(t)))
        $Fun(t::GridBundle) = GridBundle($Fun(coordinates(t)),immersion(t))
        $Fun(t::ProductSpace{V}) where V = ProductSpace{V}($Fun.(split(t)))
        $Fun(t::LinearCache{L,G,T,typeof($fun)} where {L,G,T}) = t
        function $Fun(t::LinearCache)
            out = $Fun(points(t))
            LinearCache(t,linearcache(out),$fun)
        end
    end
    Fun≠:GaussLegendre && @eval $Fun(t::AbstractVector) = LinearCache(t,$fun)
    Fun∉(:GaussLegendre,:ChebyshevQuadrature,:ClenshawCurtis) && @eval $Fun(t::TensorField) = TensorField($Fun(base(t)),fiber(t))
end
for fun ∈ (:gausslegendre,:ChebyshevVector,:clenshawcurtis,:trapzweights)
    @eval $fun(t) = linearcache(t,$fun)
end

metricvolume(f) = principalnorm(base(f))
metricvolume(f,j::Int) = metricvolume(f,Val(j))
metricvolume(f,::Val{J}) where J = sqrt.(abs.(getindex.(metrictensor(f),J,J)))
metricfiber(f) = fiber(principalaction(f))
metricfiber(f,j::Int) = metricfiber(f,Val(j))
metricfiber(f,::Val{J}) where J = fiber(f).*sqrt.(abs.(getindex.(metrictensor(f),J,J)))

for (fun,Fun) ∈ ((:trapz,:trapzweights),(:chebyshev,:ChebyshevVector),(:clenshawcurtis,:clenshawcurtis),(:gausslegendre,:gausslegendre))
    @eval begin
        $(Symbol(:integral_,fun))(t,w::AbstractVector=$Fun(t)) = integral_riesz(t,w)
        $(Symbol(:integrate_,fun))(t,w::AbstractVector=$Fun(t)) = integrate_riesz(t,w)
        $(Symbol(:integral_,fun))(t,j::Int,w::AbstractVector=$Fun(split(points(t))[j])) = integral_riesz(t,j,w)
        $(Symbol(:integrate_,fun))(t,j::Int,w::AbstractVector=$Fun(split(points(t))[j])) = integrate_riesz(t,j,w)
        $(Symbol(:integral_,fun))(t,j::Val{J},w::AbstractVector=$Fun(split(points(t))[J])) where J = integral_riesz(t,j,w)
        $(Symbol(:integrate_,fun))(t,j::Val{J},w::AbstractVector=$Fun(split(points(t))[J])) where J = integrate_riesz(t,j,w)
    end
end

integrate_riesz(f::TensorField{B,F,1} where {B,F},d::DenseVector=rieszweights(f)) = d⋅metricfiber(f)
integrate_riesz(f::TensorField{B,F,1} where {B,F},j::Int,d::DenseVector=rieszweights(f)) = integrate_riesz(f,Val(j),d)
integrate_riesz(f::TensorField{B,F,1} where {B,F},j::Val{1},d::DenseVector=rieszweights(f)) = integrate_riesz(f,d)
integrate_riesz(f::TensorField,j::Int,d::DenseVector=rieszweights(split(points(f))[j])) = integrate_riesz(f,Val(j),d)
function genweights2(n,j,f=:f,d=:(d[$j]))
    quote
        for k ∈ 1:s[$j]
            $(select1(n,j,:k)) *= $d[k]
        end
        f = $(select1(n,j,1,:(sum(f,dims=$j))))
    end
end
@generated function integrate_riesz(m::TensorField{B,F,N,T} where {B,F,T},d::Values=rieszweights(m)) where N
    quote
        s = size(m)
        f = isinduced(m)&&!isextrinsic(m) ? copy(fiber(m)) : metricfiber(m)
        $(Expr(:block,vcat([genweights2(j,j).args for j ∈ N:-1:1]...)...))
    end
end
@generated function integrate_riesz(m::TensorField{B,F,N} where {B,F},j::Val{J},d::DenseVector=rieszweights(split(points(m))[J])) where {N,J}
    quote
        s = size(m)
        f = isinduced(m)&&!isextrinsic(m) ? copy(fiber(m)) : metricfiber(m,j)
        $(genweights2(N,J,:f,:d))
        remove(base(m),j) → f
    end
end

integral_riesz(f::TensorField{B,F,1} where {B,F},d::DenseVector=rieszweights(f)) = TensorField(f,cumsum(d.*metricfiber(f)))
integral_riesz(f::TensorField{B,F,1} where {B,F},j::Int,d::DenseVector=rieszweights(f)) = integral_riesz(f,Val(j),d)
integral_riesz(f::TensorField{B,F,1} where {B,F},j::Val{1},d::DenseVector=rieszweights(f)) = integral_riesz(f,d)
integral_riesz(f::TensorField,j::Int,d::DenseVector=rieszweights(split(points(f))[j])) = integral_riesz(f,Val(j),d)
selectzeros(n,j) = :(zeros(T,$([i≠j ? :(s[$i]) : 1 for i ∈ 1:n]...)))
selectzeros2(n,j) = :(zeros(T,$([i≠j ? i<j ? :(s[$i]) : :(s[$i]-1) : 1 for i ∈ 1:n]...)))
function gencumweights2(n,j,d=:(d[$j]),f=j≠1 ? :i : :f)
    quote
        @threads for k ∈ 1:s[$j]
            $(select1(n,j,:k,f)) .*= $d[k]
        end
        i = cumsum($f,dims=$j)
    end
end
for N ∈ 2:5
    @eval function integral_riesz(m::TensorField{B,T,$N} where B,d::Values=rieszweights(m)) where T
        s = size(m)
        f = isinduced(m)&&!isextrinsic(m) ? copy(fiber(m)) : metricfiber(m)
        $(Expr(:block,vcat([gencumweights2(N,j,:(d[$j])).args for j ∈ 1:N]...)...))
        TensorField(base(m), i)
    end
    for J ∈ 1:N
        @eval function integral_riesz(m::TensorField{B,T,$N} where B,j::Val{$J},d::DenseVector=rieszweights(split(points(m))[$J])) where T
            s = size(m)
            f = isinduced(m)&&!isextrinsic(m) ? copy(fiber(m)) : metricfiber(m,j)
            $(gencumweights2(N,J,:d,:f))
            TensorField(base(m), i)
        end
    end
end

integrate(args...) = trapz(args...)

arclength(f::DenseVector) = sum(value.(abs.(diff(f))))
function trapz(f::TensorField{B,F,1} where {B,F},d::DenseVector=diff(points(f)))
    g = metricfiber(f)
    sum((d/2).*(g[2:end]+g[1:end-1]))
end
trapz1(f::DenseVector,h::Real) = h*((f[1]+f[end])/2+sum(f[2:end-1]))
trapz(f::TensorField{B,F,1} where {B,F},j::Int) = trapz(f,Val(j))
trapz(f::TensorField{B,F,1} where {B,F},j::Val{1}) = trapz(f)
trapz(f::TensorField,j::Int) = trapz(f,Val(j))
@generated function trapz(m::TensorField{B,T,N,<:AlignedSpace} where B,j::Val{J}) where {T,N,J}
    quote
        h,s = step(split(points(m))[J]),size(m)
        f = isinduced(m)&&!isextrinsic(m) ? fiber(m) : metricfiber(m,j)
        TensorField(remove(base(m),j), $(gentrapz1(N,J)))
    end
end
gentrapz1(n,j,h=:h,f=:f) = :($h*(($(select1(n,j,1,f))+$(select1(n,j,:(size(f)[$j]),f)))/2+$(select1(n,j,1,:(sum($(select1(n,j,:(2:$(:end)-1),f)),dims=$j))))))
@generated function trapz1(f::AbstractArray{T,N} where T,h::D...) where {N,D<:Real}
    Expr(:block,:(s=size(f)),
         [:(i = $(gentrapz1(j,j,:(h[$j]),j≠N ? :i : :f,))) for j ∈ N:-1:1]...)
end
function gentrapz2(n,j,f=:f,d=:(d[$j]))
    z = n≠1 ? :zeros : :zero
    quote
        for k ∈ 1:s[$j]-1
            $(select1(n,j,:k)) = $d[k]*($(select1(n,j,:k,f))+$(select1(n,j,:(k+1),f)))
        end
        $(select1(n,j,:(s[$j]))) = $z(eltype(f),$((:(s[$i]) for i ∈ 1:n if i≠j)...))
        f = $(select1(n,j,1,:(sum(f,dims=$j))))
    end
end
function trapz(f::TensorField{B,F,1,<:IntervalRange} where {B<:AbstractReal,F})
    trapz1(fiber(f),step(points(f)))
end
@generated function trapz(f::TensorField{B,F,N,<:AlignedSpace{N}} where {B,F}) where N
    quote
        met = isinduced(f)&&!isextrinsic(f) ? fiber(f) : metricfiber(f,j)
        trapz1(met,$([:(step(points(f).v[$j])) for j ∈ 1:N]...))
    end
end
@generated function trapz(m::TensorField{B,F,N,T} where {B,F,T},D::Values=diff.(points(m).v)) where N
    quote
        c = isinduced(m)&&!isextrinsic(m) ? fiber(m) : metricfiber(m)
        f,s,d = similar(c),size(c),D./2
        $(Expr(:block,vcat([gentrapz2(j,j,j≠N ? :f : :c).args for j ∈ N:-1:1]...)...))
    end
end
@generated function trapz(m::TensorField{B,F,N} where {B,F},j::Val{J}) where {N,J}
    quote
        D = diff(split(points(m))[J])
        c = isinduced(m)&&!isextrinsic(m) ? copy(fiber(m)) : metricfiber(m,j)
        f,s,d = similar(c),size(c),D/2
        $(gentrapz2(N,J,:c,:d))
        remove(base(m),j) → f
    end
end

integral(args...) = cumtrapz(args...)
const ∫ = integral

refdiff(x::Global) = ref(x)
refdiff(x) = x[2:end]

isregular(f::IntervalMap) = prod(.!iszero.(fiber(speed(f))))

Grassmann.metric(f::TensorField,g::TensorField) = maximum(fiber(abs(f-g)))
LinearAlgebra.norm(f::IntervalMap,g::IntervalMap) = arclength(f-g)

function arcresample(f::IntervalMap,i::Int=length(f))
    at = arctime(f)
    ts = at.(LinRange(0,points(at)[end],i))
    TensorField(ts, f.(ts))
end
function arcsample(f::IntervalMap,i::Int=length(f))
    at = arctime(f)
    ral = LinRange(0,points(at)[end],i)
    ts = at.(ral)
    TensorField(ral, f.(ts))
end

arcparametrize(f::IntervalMap) = TensorField(fiber(arclength(f)),fiber(f))
arctime(f) = TensorField(fiber(arclength(f)), points(f))
arcsteps(f::IntervalMap) = Real.(abs.(diff(fiber(f)),refdiff(metricextensor(f))))
totalarclength(f::IntervalMap) = sum(arcsteps(f))
function arclength(f::IntervalMap)
    int = cumsum(arcsteps(f))
    pushfirst!(int,zero(eltype(int)))
    TensorField(base(f), int)
end # cumtrapz(speed(f))
function cumtrapz(f::TensorField{B,F,1} where {B,F},d::DenseVector=diff(points(f)))
    g = metricfiber(f)
    i = (d/2).*cumsum(g[2:end]+g[1:end-1])
    pushfirst!(i,zero(eltype(i)))
    TensorField(base(f), i)
end
function cumtrapz1(f::DenseVector,h::Real)
    i = (h/2)*cumsum(f[2:end]+f[1:end-1])
    pushfirst!(i,zero(eltype(i)))
    return i
end
cumtrapz(f::TensorField{B,F,1} where {B,F},j::Int) = cumtrapz(f,Val(j))
cumtrapz(f::TensorField{B,F,1} where {B,F},j::Val{1}) = cumtrapz(f)
cumtrapz(f::TensorField,j::Int) = cumtrapz(f,Val(j))
@generated function cumtrapz(m::TensorField{B,T,N,<:AlignedSpace{N}} where B,j::Val{J}) where {T,N,J}
    quote
        f = isinduced(m)&&!isextrinsic(m) ? fiber(m) : metricfiber(m,j)
        h,s = step(split(points(m))[J]),size(m)
        TensorField(base(m),cat($(selectzeros(N,J)),$(gencumtrapz1(N,J)),dims=$J))
    end
end
gencat(n,j=n,cat=n≠2 ? :cat : j≠2 ? :vcat : :hcat) = :($cat($(selectzeros2(n,j)),$(j≠1 ? gencat(n,j-1) : :i);$((cat≠:cat ? () : (Expr(:kw,:dims,j),))...)))
gencumtrapz1(n,j,h=:h,f=:f) = :(($h/2)*cumsum($(select1(n,j,:(2:$(:end)),f)).+$(select1(n,j,:(1:$(:end)-1),f)),dims=$j))
@generated function cumtrapz1(f::AbstractArray{T,N},h::D...) where {T,N,D<:Real}
    Expr(:block,:(s=size(f)),
         [:(i = $(gencumtrapz1(N,j,:(h[$j]),j≠1 ? :i : :f,))) for j ∈ 1:N]...,
        gencat(N))
end
function gencumtrapz2(n,j,d=:(d[$j]),f=j≠1 ? :i : :f)
    quote
        i = $(select1(n,j,:(2:$(:end)),f)).+$(select1(n,j,:(1:$(:end)-1),f))
        @threads for k ∈ 1:s[$j]-1
            $(select1(n,j,:k,:i)) .*= $d[k]
        end
        i = cumsum(i,dims=$j)
    end
end
function cumtrapz(f::TensorField{B,F,1,<:IntervalRange} where {B<:AbstractReal,F})
    TensorField(base(f), cumtrapz1(fiber(f),step(points(f))))
end
for N ∈ 2:5
    @eval function cumtrapz(f::TensorField{B,F,$N,<:AlignedSpace{$N}} where {B,F})
        met = isinduced(f)&&!isextrinsic(f) ? fiber(f) : metricfiber(f,j)
        TensorField(base(f), cumtrapz1(met,$([:(step(points(f).v[$j])) for j ∈ 1:N]...)))
    end
    @eval function cumtrapz(m::TensorField{B,T,$N} where {B,F},D::Values=diff.(points(m).v)) where T
        f = isinduced(m)&&!isextrinsic(m) ? fiber(m) : metricfiber(m)
        s,d = size(m),D./2
        $(Expr(:block,vcat([gencumtrapz2(N,j,:(d[$j])).args for j ∈ 1:N]...)...))
        TensorField(base(m), $(gencat(N)))
    end
    for J ∈ 1:N
        @eval function cumtrapz(m::TensorField{B,T,$N} where {B,F},j::Val{$J}) where T
            D = diff(split(points(m))[$J])
            f = isinduced(m)&&!isextrinsic(m) ? copy(fiber(m)) : metricfiber(m,j)
            s,d = size(m),D/2
            $(gencumtrapz2(N,J,:d,:f))
            TensorField(base(m), cat($(selectzeros(N,J)),i,dims=$J))
        end
    end
end
function linecumtrapz(γ::IntervalMap,f::Function)
    cumtrapz(TensorField(base(γ),f.(fiber(γ)).⋅fiber(gradient(γ))))
end

# Haar

function integrate_haar(f,z,θ=range(-pi,pi,70))
    N = length(θ)
    out = 0z
    for i ∈ 1:N
        out .+= f(fiber(θ)[i],z)
    end
    out/N
end

function integral_haar(f,z,θ=range(-pi,pi,70))
    N = length(θ)
    out = zeros(typeof(z),N)
    out[1] = f(fiber(θ)[1],z)
    for i ∈ 2:N
        out[i] = out[i-1]+f(fiber(θ)[i],z)
    end
    TensorField(θ,out/N)
end

# Lebesgue

function minmax(f)
    lo,hi = f[1],f[1]
    for fi ∈ f
        (fi < lo) && (lo = fi)
        (fi > hi) && (hi = fi)
    end
    return (lo,hi)
end

export layercake, indefintegrate, indefintegrate2

cakelayer(f,y) = integrate(y<0 ? -(f.≤y) : f.≥y)
function layercake(f,n::Int=length(f))
    y = range(minmax(fiber(f))...,length(f))
    TensorField(y,cakelayer.(Ref(f),y))
end

export ArrayFunction

struct ArrayFunction{T,N,F} <: DenseArray{T,N}
    f::F
    v::Array{T,N}
end

ArrayFunction(v::Array,f) = ArrayFunction(f,f.(v))

Base.getindex(x::ArrayFunction,n::Int) = getindex(x.v,n)
Base.getindex(x::ArrayFunction,n::Int...) = getindex(x.v,n...)
Base.size(x::ArrayFunction) = size(x.v)
Base.length(x::ArrayFunction) = length(x.v)

indefstep(F,h) = Base.Fix1(Base.Fix1(indefstep,F),h)
indefstep(F,h,i) = (h/2)*(F(i-1)+F(i))

countindef(F,h) = Base.Fix1(Base.Fix1(countindef,F),h)
countindef(F,h,x) = (first(x)+1) => (last(x) + indefstep(F,h,first(x)+1))

countindef2(F,h,n) = Base.Fix1(Base.Fix1(Base.Fix1(countindef2,F),h),n)
function countindef2(F,h,n,x)
    k = first(x)+1
    k => (last(x) + indefstep(F,h,k) + indefstep(F,h,n+2-k))
end

function indefintegrate(f::TensorField{B,F,N,M,<:ArrayFunction} where {B,F,N,M})
    i = integrate(f)
    h,n = step(points(f)),length(f)
    cv = CountableVector(points(f))
    F = fiber(f).f∘AbstractAnalysis.counter(cv)
    G = countindef(F,h)
    Limit(1=>zero(typeof(i)),n=>i,n,supnorm(indefstep(F,h,n)),G)
end

function indefintegrate2(f::TensorField{B,F,N,M,<:ArrayFunction} where {B,F,N,M})
    i = integrate(f)
    h,n = step(points(f)),length(f)
    cv = CountableVector(points(f))
    F = fiber(f).f∘AbstractAnalysis.counter(cv)
    G = countindef2(F,h,n)
    Limit(n=>i,n=>i,n,supnorm(indefstep(F,h,n)+indefstep(F,h,1)),G)
end

