#ifndef NUMERICAL_HPP
#define NUMERICAL_HPP

#include <algorithm>
#include <vector>
#include "../mt.hpp"
#include "../utility/pixel_index.hpp"
#ifdef __CUDACC__
#include "../cu.hpp"
#endif

namespace tipl
{

template<typename iterator,typename F>
__INLINE__ void apply_range(iterator from,iterator to,F&& f)
{
    for(; from != to; ++from)
        *from = f(*from);
}

template<typename iterator1,typename iterator2,typename F>
__INLINE__ void apply_range(iterator1 from,iterator1 to,iterator2 rhs,F&& f)
{
    for(; from != to; ++from,++rhs)
        *from = f(*from,*rhs);
}

template<typename input_iterator,typename output_iterator>
inline void gradient(input_iterator src_from,input_iterator src_to,
                     output_iterator dest_from,unsigned int src_shift,unsigned int dest_shift)
{
    input_iterator src_from2 = src_from+src_shift;
    if(dest_shift)
    {
        output_iterator dest_from_beg = dest_from;
        dest_from += dest_shift;
        std::fill(dest_from_beg,dest_from,0);
    }
    for (; src_from2 < src_to; ++src_from,++src_from2,++dest_from)
        (*dest_from) = (*src_from2) - (*src_from);

    if(dest_shift < src_shift)
        std::fill(dest_from,dest_from+(src_shift-dest_shift),0);
}

template<typename PixelImageType,typename VectorImageType>
inline void gradient(const PixelImageType& src,VectorImageType& dest_,unsigned int src_shift,unsigned int dest_shift)
{
    VectorImageType dest(src.shape());
    gradient(src.begin(),src.end(),dest.begin(),src_shift,dest_shift);
    dest.swap(dest_);
}

template<typename PixelImageType,typename VectorImageType>
void gradient(const PixelImageType& src,VectorImageType& dest)
{
    dest.clear();
    dest.resize(src.shape());
    size_t shift = 1;
    for (unsigned int index = 0; index < PixelImageType::dimension; ++index)
    {
        typename PixelImageType::const_iterator in_from1 = src.begin();
        typename PixelImageType::const_iterator in_from2 = src.begin()+shift;
        typename VectorImageType::iterator out_from = dest.begin();
        typename PixelImageType::const_iterator in_to = src.end();
        for (; in_from2 != in_to; ++in_from1,++in_from2,++out_from)
            (*out_from)[index] = (*in_from2 - *in_from1);
        shift *= src.shape()[index];
    }
}

template<typename PixelImageType,typename VectorImageType>
void gradient_sobel(const PixelImageType& src,VectorImageType& dest)
{
    dest.clear();
    dest.resize(src.shape());
    size_t shift = 1;
    for (unsigned int index = 0; index < PixelImageType::dimension; ++index)
    {
        auto in_from1 = src.begin();
        auto in_from2 = src.begin()+shift+shift;
        auto out_from = dest.begin()+shift;
        auto in_to = src.end();
        for (; in_from2 != in_to; ++in_from1,++in_from2,++out_from)
            (*out_from)[index] = (*in_from2 - *in_from1);
        shift *= src.shape()[index];
    }
}

template<typename PixelImageType,typename GradientImageType>
void gradient(const PixelImageType& src,std::vector<GradientImageType>& dest)
{
    dest.resize(PixelImageType::dimension);
    size_t shift = 1;
    for (unsigned int index = 0; index < PixelImageType::dimension; ++index)
    {
        dest[index].resize(src.shape());
        gradient(src,dest[index],shift,0);
        shift *= src.shape()[index];
    }
}

template<typename T,typename std::enable_if<T::dimension == 3,bool>::type = true>
__INLINE__ tipl::vector<3> gradient_at(const T& I,const pixel_index<3>& index)
{
    auto pos = index.index();
    return tipl::vector<3>(index.x()+1 < I.width() && index.x() ? float(I[pos+1]-I[pos-1]) : 0.0f,
                           index.y()+1 < I.height() && index.y() ? float(I[pos+I.width()]-I[pos-I.width()]) : 0.0f,
                           index.z()+1 < I.depth() && index.z() ? float(I[pos+I.plane_size()]-I[pos-I.plane_size()]) : 0.0f);
}

template<typename T,typename std::enable_if<T::dimension == 2,bool>::type = true>
__INLINE__ tipl::vector<2> gradient_at(const T& I,const pixel_index<2>& index)
{
    auto pos = index.index();
    return tipl::vector<2>(index.x()+1 < I.width() && index.x() ? float(I[pos+1]-I[pos-1]) : 0.0f,
                           index.y()+1 < I.height() && index.y() ? float(I[pos+I.width()]-I[pos-I.width()]) : 0.0f);
}

template<typename InputImageType,typename OutputImageType>
void gradient_2x(const InputImageType& in,OutputImageType& out)
{
    gradient(in,out,2,1);
}

template<typename InputImageType,typename OutputImageType>
void gradient_2y(const InputImageType& in,OutputImageType& out)
{
    gradient(in,out,in.width() << 1,in.width());
}

template<typename InputImageType,typename OutputImageType>
void gradient_2z(const InputImageType& in,OutputImageType& out)
{
    gradient(in,out,in.shape().plane_size() << 1,in.shape().plane_size());
}

template<typename iterator1,typename iterator2>
void pdf2cdf(iterator1 lhs_from,iterator1 lhs_to,iterator2 out)
{
    iterator2 prev_out = out;
    *out = *lhs_from;
    ++out;
    for (++lhs_from; lhs_from != lhs_to; ++lhs_from,++out)
    {
        *out = *prev_out + *lhs_from;
        prev_out = out;
    }
}

template<typename iterator1,typename iterator2>
void cdf2pdf(iterator1 lhs_from,iterator1 lhs_to,iterator2 out)
{
    iterator2 prev_out = out;
    *out = *lhs_from;
    ++out;
    for (++lhs_from; lhs_from != lhs_to; ++lhs_from,++out)
    {
        *out = *lhs_from-*prev_out;
        prev_out = out;
    }
}

template<typename iterator>
auto norm2(iterator lhs_from,iterator lhs_to)
{
    typename std::iterator_traits<iterator>::value_type result(0);
    for (; lhs_from != lhs_to; ++lhs_from)
        result += (*lhs_from)*(*lhs_from);
    return std::sqrt(result);
}

template<typename image_type>
auto norm2(const image_type&& I)
{
    return norm2(I.begin(),I.end());
}

template<typename iterator>
__INLINE__ void square(iterator lhs_from,iterator lhs_to)
{
    apply_range(lhs_from,lhs_to,[](auto v){return v*v;});
}

template<typename image_type>
__INLINE__ void square(image_type&& I)
{
    square(I.begin(),I.end());
}

template<typename iterator>
__INLINE__ void square_root(iterator lhs_from,iterator lhs_to)
{
    apply_range(lhs_from,lhs_to,[](auto v){return std::sqrt(v);});
}

template<typename image_type>
__INLINE__ void square_root(image_type&& I)
{
    square_root(I.begin(),I.end());
}

template<typename iterator>
__INLINE__ void log(iterator lhs_from,iterator lhs_to)
{
    apply_range(lhs_from,lhs_to,[](auto v){return std::log(v);});
}

template<typename image_type>
__INLINE__ void log(image_type&& I)
{
    log(I.begin(),I.end());
}

template<typename iterator>
__INLINE__ void exp(iterator lhs_from,iterator lhs_to)
{
    apply_range(lhs_from,lhs_to,[](auto v){return std::exp(v);});
}

template<typename image_type>
__INLINE__ void exp(image_type&& I)
{
    exp(I.begin(),I.end());
}

template<typename iterator>
__INLINE__ void neg(iterator lhs_from,iterator lhs_to)
{
    apply_range(lhs_from,lhs_to,[](auto v){return -v;});
}

template<typename image_type>
__INLINE__ void neg(image_type&& I)
{
    neg(I.begin(),I.end());
}

template<typename iterator>
__INLINE__ void abs(iterator lhs_from,iterator lhs_to)
{
    apply_range(lhs_from,lhs_to,[](auto v){return std::abs(v);});
}

template<typename image_type>
__INLINE__ void abs(image_type&& I)
{
    abs(I.begin(),I.end());
}

// ===========================================================================
// Operator Functions (Iterators & Pure CPU algorithms)
// ===========================================================================

template<typename iterator1,typename iterator2>
__INLINE__ void add(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a+b;});
}

template<typename iterator1,typename iterator2>
__INLINE__ void minus(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a-b;});
}

template<typename iterator1,typename iterator2>
__INLINE__ void multiply(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a*b;});
}

template<typename iterator1,typename iterator2>
__INLINE__ void divide(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a/b;});
}

template<typename image_type1,typename image_type2>
inline void divide(image_type1&& I,const image_type2& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] /= I2[index];});
}

template<typename iterator1,typename iterator2>
__INLINE__ void greater(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a > b ? 1 : 0;});
}

template<typename image_type1,typename image_type2>
void greater(image_type1&& I,const image_type2& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = (I[index] > I2[index] ? 1 : 0);});
}

template<typename iterator1,typename iterator2>
__INLINE__ void lesser(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a < b ? 1 : 0;});
}

template<typename image_type1,typename image_type2>
inline void lesser(image_type1&& I,const image_type2& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = (I[index] < I2[index] ? 1 : 0);});
}

template<typename iterator1,typename iterator2>
__INLINE__ void equal(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    apply_range(lhs_from,lhs_to,rhs_from,[](auto a,auto b){return a == b ? 1 : 0;});
}

template<typename image_type1,typename image_type2>
inline void equal(image_type1&& I,const image_type2& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = (I[index] == I2[index] ? 1 : 0);});
}

template<typename iterator1,typename value_type>
__INLINE__ void add_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v+value;});
}

template<typename iterator1,typename value_type>
__INLINE__ void mod_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v%value;});
}

template<typename image_type,typename value_type>
inline void mod_constant(image_type&& I,value_type value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] %= value;});
}

template<typename iterator1,typename value_type>
__INLINE__ void minus_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v-value;});
}

template<typename iterator1,typename value_type>
__INLINE__ void minus_by_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return value-v;});
}

template<typename iterator1,typename value_type>
__INLINE__ void multiply_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v*value;});
}

template<typename iterator1,typename value_type>
__INLINE__ void divide_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v/value;});
}

template<typename iterator1,typename value_type>
inline void divide_by_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return value/v;});
}

template<typename image_type1,typename image_type2>
inline void minus(image_type1&& I,const image_type2& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] -= I2[index];});
}


template<typename iterator1,typename iterator2>
void multiply_pow(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    typename std::iterator_traits<iterator1>::value_type value;
    typename std::iterator_traits<iterator1>::value_type pow;
    for (; lhs_from != lhs_to; ++lhs_from,++rhs_from)
    {
        value = *lhs_from;
        pow = *rhs_from;
        if(!value || !pow)
            continue;
        if(pow < 0)
        {
            pow = -pow;
            if(value >= 0)
                *lhs_from = (value >> pow);
            else
            {
                value = -value;
                *lhs_from = -(value >> pow);
            }
        }
        else
        {
            if(value >= 0)
                *lhs_from = (value << pow);
            else
            {
                value = -value;
                *lhs_from = -(value << pow);
            }
        }
    }
}

template<typename image_type1,typename image_type2>
inline void multiply_pow(image_type1&& I,const image_type2& I2)
{
    multiply_pow(I.begin(),I.end(),I2.begin());
}

template<typename iterator1,typename value_type>
void multiply_pow_constant(iterator1 lhs_from,iterator1 lhs_to,value_type pow)
{
    typename std::iterator_traits<iterator1>::value_type value;
    if(pow == 0)
        return;
    if(pow > 0)
    {
        for (; lhs_from != lhs_to; ++lhs_from)
        {
            value = *lhs_from;
            if(value >= 0)
                *lhs_from = (value << pow);
            else
            {
                value = -value;
                *lhs_from = -(value << pow);
            }
        }
    }
    else
    {
        pow = -pow;
        for (; lhs_from != lhs_to; ++lhs_from)
        {
            value = *lhs_from;
            if(value >= 0)
                *lhs_from = (value >> pow);
            else
            {
                value = -value;
                *lhs_from = -(value >> pow);
            }
        }
    }
}

template<typename image_type,typename value_type>
void multiply_pow_constant(image_type&& I,value_type value)
{
    multiply_pow_constant(I.begin(),I.end(),value);
}

template<typename iterator1,typename iterator2>
void divide_pow(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    typename std::iterator_traits<iterator1>::value_type value;
    typename std::iterator_traits<iterator1>::value_type pow;
    for (; lhs_from != lhs_to; ++lhs_from,++rhs_from)
    {
        value = *lhs_from;
        pow = *rhs_from;
        if(!value || !pow)
            continue;
        if(pow < 0)
        {
            pow = -pow;
            if(value >= 0)
                *lhs_from = (value << pow);
            else
            {
                value = -value;
                *lhs_from = -(value << pow);
            }
        }
        else
        {
            if(value >= 0)
                *lhs_from = (value >> pow);
            else
            {
                value = -value;
                *lhs_from = -(value >> pow);
            }
        }
    }
}

template<typename image_type1,typename image_type2>
void divide_pow(image_type1&& I,const image_type2& I2)
{
    divide_pow(I.begin(),I.end(),I2.begin());
}

template<typename iterator1,typename value_type>
void divide_pow_constant(iterator1 lhs_from,iterator1 lhs_to,value_type pow)
{
    typename std::iterator_traits<iterator1>::value_type value;
    if(pow == 0)
        return;
    if(pow > 0)
    {
        for (; lhs_from != lhs_to; ++lhs_from)
        {
            value = *lhs_from;
            if(value >= 0)
                *lhs_from = (value >> pow);
            else
            {
                value = -value;
                *lhs_from = -(value >> pow);
            }
        }
    }
    else
    {
        pow = -pow;
        for (; lhs_from != lhs_to; ++lhs_from)
        {
            value = *lhs_from;
            if(value >= 0)
                *lhs_from = (value << pow);
            else
            {
                value = -value;
                *lhs_from = -(value << pow);
            }
        }
    }
}

template<typename image_type,typename value_type>
void divide_pow_constant(image_type&& I,value_type value)
{
    divide_pow_constant(I.begin(),I.end(),value);
}

template<typename input_iterator>
__INLINE__ auto min_value(input_iterator from,input_iterator to)
{
    if(from == to)
        return typename std::iterator_traits<input_iterator>::value_type(0);
    auto m = *from;
    for(;from != to;++from)
        if(*from < m)
            m = *from;
    return m;
}

template<typename input_iterator>
__INLINE__ auto max_value(input_iterator from,input_iterator to)
{
    if(from == to)
        return typename std::iterator_traits<input_iterator>::value_type();
    auto m = *from;
    for(;from != to;++from)
        if(*from > m)
            m = *from;
    return m;
}

template<typename container_type>
__INLINE__ typename container_type::value_type max_abs_value(const container_type& image)
{
    typename container_type::value_type max_value = 0;
    auto from = image.begin();
    auto to = image.end();
    for (; from != to; ++from)
    {
        float value = *from;
        if (value > max_value)
            max_value = value;
        else if (-value > max_value)
            max_value = -value;
    }
    return max_value;
}

template<typename iterator_type,typename value_type>
__INLINE__ void minmax_value(iterator_type iter,iterator_type end,value_type& minv,value_type& maxv)
{
    if(iter == end)
        return;
    auto min_value = *iter;
    auto max_value = *iter;
    for(++iter; iter != end; ++iter)
    {
        auto value = *iter;
        if(value > max_value)
            max_value = value;
        else if(value < min_value)
            min_value = value;
    }
    minv = min_value;
    maxv = max_value;
}

template<typename iterator1,typename value_type>
__INLINE__ void greater_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v > value ? 1 : 0;});
}

template<typename iterator1,typename value_type>
__INLINE__ void lesser_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v < value ? 1 : 0;});
}

template<typename iterator1,typename value_type>
__INLINE__ void equal_constant(iterator1 lhs_from,iterator1 lhs_to,value_type value)
{
    apply_range(lhs_from,lhs_to,[=](auto v){return v == value ? 1 : 0;});
}

template<typename iterator1,typename iterator2>
__INLINE__ void masking(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    for (; lhs_from != lhs_to; ++lhs_from,++rhs_from)
        if(*rhs_from)
            *lhs_from = 0;
}

template<typename iterator1,typename iterator2,typename T>
__INLINE__ void masking_by_value(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from,T value)
{
    for (; lhs_from != lhs_to; ++lhs_from,++rhs_from)
        if(*rhs_from > value)
            *lhs_from = 0;
}


template<typename iterator1,typename iterator2>
__INLINE__ void preserve(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from)
{
    for (; lhs_from != lhs_to; ++lhs_from,++rhs_from)
        if(*rhs_from == typename std::iterator_traits<iterator2>::value_type(0))
            *lhs_from = typename std::iterator_traits<iterator1>::value_type(0);
}

template<typename iterator1,typename iterator2,typename T>
__INLINE__ void preserve_by_value(iterator1 lhs_from,iterator1 lhs_to,iterator2 rhs_from,T value)
{
    for (; lhs_from != lhs_to; ++lhs_from,++rhs_from)
        if(*rhs_from < value)
            *lhs_from = typename std::iterator_traits<iterator1>::value_type(0);
}

template<typename InputIter,typename value_type>
__INLINE__ void upper_threshold(InputIter from,InputIter to,value_type upper)
{
    apply_range(from,to,[=](auto v){return v > upper ? upper : v;});
}

template<typename InputIter,typename value_type>
__INLINE__ void lower_threshold(InputIter from,InputIter to,value_type lower)
{
    apply_range(from,to,[=](auto v){return v < lower ? lower : v;});
}

template<typename T,typename V>
__INLINE__ void upper_lower_threshold(T from,T to,V lower,V upper)
{
    apply_range(from,to,[=](auto v){return v > upper ? upper : (v < lower ? lower : v);});
}

template<typename T,typename U,typename V>
__INLINE__ void upper_lower_threshold2(T from,T to,U out,V lower,V upper)
{
    for(;from != to;++from,++out)
    {
        auto v = *from;
        if(v > upper)
            *out = upper;
        else if(v < lower)
            *out = lower;
        else
            *out = v;
    }
}

template<typename InputIter,typename OutputIter>
__INLINE__ void normalize_upper_lower2(InputIter from,InputIter to,OutputIter out,float upper_limit)
{
    if(from == to)
        return;
    auto min_v = *from;
    auto max_v = *from;
    minmax_value(from,to,min_v,max_v);
    auto range = max_v-min_v;
    if(range == 0)
        return;
    upper_limit /= range;
    for(;from != to;++from,++out)
        *out = (*from-min_v)*upper_limit;
}

// ===========================================================================
// Memory-Aware Functions (SFINAE CPU Dispatch)
// ===========================================================================

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
add(T& I,const U& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] += I2[index];});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
add_constant(T& I,U v)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] += v;});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
minus_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] -= value;});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
minus_by_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = value - I[index];});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
divide_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] /= value;});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
divide_by_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = value/I[index];});
}


template<typename image_type1,typename image_type2>
inline void multiply(image_type1&& I,const image_type2& I2)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] *= I2[index];});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
multiply_constant(T& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] *= value;});
}


template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
greater_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = (I[index] > value ? 1 : 0);});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
lesser_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = (I[index] < value ? 1 : 0);});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
equal_constant(T&& I,U value)
{
    serial_or_parallel(I.size(),[&](size_t index){I[index] = (I[index] == value ? 1 : 0);});
}


template<typename T, std::enable_if_t<memory_location<T>::at != CUDA, int> = 0>
inline auto min_value(const T& data)
{
    if(data.size() < 1024*1024 || max_thread_count < 2)
        return min_value(data.begin(),data.end());

    std::mutex mutex;
    auto min_v = data[0];
    tipl::par_for<ranged>(data.begin(),data.end(),[&](auto beg,auto end)
    {
        auto v = min_value(beg,end);
        std::lock_guard<std::mutex> lock(mutex);
        if(v < min_v)
            min_v = v;
    },std::min<size_t>(tipl::max_thread_count,8));
    return min_v;
}

template<typename T, std::enable_if_t<memory_location<T>::at != CUDA, int> = 0>
inline auto max_value(const T& data)
{
    if(data.size() < 1024*1024 || max_thread_count < 2)
        return max_value(data.begin(),data.end());

    std::mutex mutex;
    auto max_v = data[0];

    tipl::par_for<ranged>(data.begin(),data.end(),[&](auto beg,auto end)
    {
        auto v = max_value(beg,end);
        std::lock_guard<std::mutex> lock(mutex);
        if(v > max_v)
            max_v = v;
    },std::min<size_t>(tipl::max_thread_count,8));
    return max_v;
}

template<typename T,typename value_type>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
minmax_value(const T& data,value_type& minv,value_type& maxv)
{
    if(data.empty())
        return;

    if(data.size() < 1024*1024 || max_thread_count < 2)
    {
        minmax_value(data.begin(),data.end(),minv,maxv);
        return;
    }

    std::mutex mutex;
    auto min_v = data[0];
    auto max_v = data[0];
    tipl::par_for<ranged>(data.begin(),data.end(),[&](auto beg,auto end)
    {
        value_type min_v_(*beg),max_v_(*beg);
        minmax_value(beg,end,min_v_,max_v_);
        std::lock_guard<std::mutex> lock(mutex);
        if(min_v_ < min_v)
            min_v = min_v_;
        if(max_v_ > max_v)
            max_v = max_v_;
    },std::min<size_t>(tipl::max_thread_count,8));
    minv = min_v;
    maxv = max_v;
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
masking(T&& I,const U& I2)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {masking(I.begin()+from,I.begin()+to,I2.begin()+from);});
}

template<typename T,typename U,typename V>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
masking_by_value(T&& I,const U& I2,V value)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {masking_by_value(I.begin()+from,I.begin()+to,I2.begin()+from,value);});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
preserve(T&& I,const U& I2)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {preserve(I.begin()+from,I.begin()+to,I2.begin()+from);});
}

template<typename T,typename U,typename V>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
preserve_by_value(T&& I,const U& I2,V value)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {preserve_by_value(I.begin()+from,I.begin()+to,I2.begin()+from,value);});
}

template<typename T,typename V>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
upper_threshold(T& I,V value)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {upper_threshold(I.begin()+from,I.begin()+to,value);});
}

template<typename T>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
upper_percentile_threshold(T& I,float percentile)
{
    if(I.empty() || percentile <= 0.0f || percentile >= 100.0f)
        return;
    using value_type = typename T::value_type;
    std::vector<value_type> buf;
    buf.reserve(I.size());
    for(const auto& v : I)
        if(v > value_type(0))
            buf.push_back(v);
    if(buf.empty())
        buf.assign(I.begin(),I.end());
    size_t idx = static_cast<size_t>(static_cast<double>(buf.size()) * (static_cast<double>(percentile) / 100.0));
    if(idx >= buf.size())
        idx = buf.size() - 1;
    std::nth_element(buf.begin(),buf.begin() + idx,buf.end());
    upper_threshold(I,buf[idx]);
}

template<typename T,typename V>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
lower_threshold(T& I,V value)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {lower_threshold(I.begin()+from,I.begin()+to,value);});
}

template<typename T>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
upper_lower_threshold(T& I,typename T::value_type lower,typename T::value_type upper)
{
    serial_or_ranged_size(I.size(),[&](size_t from,size_t to)
                          {upper_lower_threshold(I.begin()+from,I.begin()+to,lower,upper);});
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at != CUDA, void>
normalize_upper_lower2(const T& in,U& out,float upper_limit)
{
    if(in.empty())
        return;
    float min_v(0),max_v(0);
    minmax_value(in,min_v,max_v);
    float range = max_v-min_v;
    if(range == 0.0f)
        return;
    upper_limit /= range;
    out.resize(in.shape());

    tipl::par_for<sequential>(in.size(),[&](size_t i)
    {
        out[i] = (in[i]-min_v)*upper_limit;
    },std::min<size_t>(tipl::max_thread_count,8));
}

#ifdef __CUDACC__

template<typename T,typename U>
__global__ void add_cuda_kernel(T I,U I2)
{
    TIPL_FOR(index,I.size())
        I[index] += I2[index];
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
add(T& I,const U& I2)
{
    TIPL_RUN(add_cuda_kernel,I.size())
        (tipl::make_shared(I),tipl::make_shared(I2));
}

template<typename T,typename U>
__global__ void add_constant_cuda_kernel(T I,U v)
{
    TIPL_FOR(index,I.size())
        I[index] += v;
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
add_constant(T& I,U v)
{
    TIPL_RUN(add_constant_cuda_kernel,I.size())
        (tipl::make_shared(I),v);
}

template<typename T,typename U>
__global__ void multiply_constant_cuda_kernel(T I,U v)
{
    TIPL_FOR(index,I.size())
        I[index] *= v;
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
multiply_constant(T& I,U value)
{
    TIPL_RUN(multiply_constant_cuda_kernel,I.size())
        (tipl::make_shared(I),value);
}

template<typename T, std::enable_if_t<memory_location<T>::at == CUDA, int> = 0>
inline auto min_value(const T& data)
{
    return cu_eval(thrust::min_element(thrust::device,data.data(),data.data()+data.size()));
}

template<typename T, std::enable_if_t<memory_location<T>::at == CUDA, int> = 0>
inline auto max_value(const T& data)
{
    return cu_eval(thrust::max_element(thrust::device,data.data(),data.data()+data.size()));
}

template<typename T,typename value_type>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
minmax_value(const T& data,value_type& minv,value_type& maxv)
{
    if(data.empty())
        return;
    auto result = thrust::minmax_element(thrust::device,
                                 data.data(),data.data()+data.size());
    minv = cu_eval(result.first);
    maxv = cu_eval(result.second);
}

template<typename T,typename U>
__global__ void masking_kernel(T I,U I2)
{
    TIPL_FOR(index,I.size())
        if(I2[index])
            I[index] = 0;
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
masking(T& I,const U& I2)
{
    TIPL_RUN(masking_kernel,I.size())
        (tipl::make_shared(I),tipl::make_shared(I2));
}

template<typename T,typename U>
__global__ void preserve_kernel(T I,U I2)
{
    TIPL_FOR(index,I.size())
        if(!I2[index])
            I[index] = 0;
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
preserve(T&& I,const U& I2)
{
    TIPL_RUN(preserve_kernel,I.size())
        (tipl::make_shared(I),tipl::make_shared(I2));
}

template<typename T1,typename U>
__global__ void upper_threshold_cuda_kernel(T1 I,U v)
{
    TIPL_FOR(index,I.size())
        if(I[index] > v)
            I[index] = v;
}

template<typename T,typename V>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
upper_threshold(T& I,V value)
{
    TIPL_RUN(upper_threshold_cuda_kernel,I.size())
        (tipl::make_shared(I),value);
}

template<typename T1,typename U>
__global__ void lower_threshold_cuda_kernel(T1 I,U v)
{
    TIPL_FOR(index,I.size())
        if(I[index] < v)
            I[index] = v;
}

template<typename T,typename V>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
lower_threshold(T& I,V value)
{
    TIPL_RUN(lower_threshold_cuda_kernel,I.size())
        (tipl::make_shared(I),value);
}

template<typename T1,typename U>
__global__ void upper_lower_threshold_cuda_kernel(T1 I,U lower,U upper)
{
    TIPL_FOR(index,I.size())
    {
        if(I[index] > upper)
            I[index] = upper;
        else
            if(I[index] < lower)
                I[index] = lower;
    }
}

template<typename T>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
upper_lower_threshold(T& I,typename T::value_type lower,typename T::value_type upper)
{
    TIPL_RUN(upper_lower_threshold_cuda_kernel,I.size())
        (tipl::make_shared(I),lower,upper);
}

template<typename T1, typename T2,typename value_type>
__global__  void normalize_upper_lower2_cuda_kernel(T1 in,T2 out,value_type min,value_type coef)
{
    TIPL_FOR(index,in.size())
        out[index] = value_type(in[index]-min)*coef;
}

template<typename T,typename U>
inline std::enable_if_t<memory_location<T>::at == CUDA, void>
normalize_upper_lower2(const T& in,U& out,float upper_limit)
{
    if(in.empty())
        return;
    float min_v(0),max_v(0);
    minmax_value(in,min_v,max_v);
    float range = max_v-min_v;
    if(range == 0.0f)
        return;
    upper_limit /= range;
    out.resize(in.shape());

    TIPL_RUN(normalize_upper_lower2_cuda_kernel,in.size())
        (tipl::make_shared(in),tipl::make_shared(out),min_v,upper_limit);
}

#endif

template<typename ImageType>
inline void normalize_upper_lower(ImageType& I,float upper_limit)
{
    normalize_upper_lower2(I.begin(),I.end(),I.begin(),upper_limit);
}

template<typename ImageType>
auto&& normalize(ImageType&& I,float upper_limit = 1.0f)
{
    if(I.empty())
        return std::forward<ImageType>(I);
    auto m = max_value(I);
    if(m != 0)
        multiply_constant(I,upper_limit/m);
    return std::forward<ImageType>(I);
}

template<typename ImageType>
auto&& normalize_abs(ImageType&& I,float upper_limit = 1.0f)
{
    if(I.empty())
        return std::forward<ImageType>(I);
    auto min_v = I[0];
    auto max_v = I[0];
    minmax_value(I,min_v,max_v);
    auto scale = std::max(-min_v,max_v);
    if(scale != 0)
        multiply_constant(I,upper_limit/scale);
    return std::forward<ImageType>(I);
}

template<typename container_type,typename index_type>
void get_sort_index(const container_type& c,std::vector<index_type>& idx)
{
    idx.resize(c.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),[&c](size_t i, size_t j){return c[i] < c[j];});
}

template<typename container_type,typename index_type>
void apply_sort_index(container_type& c,const std::vector<index_type>& idx)
{
    container_type new_c(c.size());
    for(size_t i = 0;i < idx.size();++i)
        new_c[i] = c[idx[i]];
    c.swap(new_c);
}

template<typename T>
tipl::vector<T::dimension,float> center_of_mass_weighted(const T& Im)
{
    std::vector<vector<T::dimension,float> > sum_mass(max_thread_count);
    std::vector<double> total_w(max_thread_count);
    par_for<sequential_with_id>(Im.shape(),[&](const auto& index,size_t id)
    {
        auto v = Im[index.index()];
        total_w[id] += v;
        tipl::vector<T::dimension,float> pos(index);
        pos *= v;
        sum_mass[id] += pos;
    });
    for(size_t i = 1;i < sum_mass.size();++i)
    {
        sum_mass[0] += sum_mass[i];
        total_w[0] += total_w[i];
    }
    if(total_w[0] != 0.0)
        sum_mass[0] /= total_w[0];
    return sum_mass[0];
}

template<typename T>
auto center_of_mass_binary(const T& Im)
{
    std::vector<tipl::vector<T::dimension> > sum_mass(max_thread_count);
    std::vector<size_t> total_w(max_thread_count);
    tipl::par_for<sequential_with_id>(Im.shape(),[&](const auto& index,size_t id)
    {
        if(Im[index.index()])
        {
            ++total_w[id];
            sum_mass[id] += tipl::vector<T::dimension>(index);
        }
    });
    for(size_t i = 1;i < sum_mass.size();++i)
    {
        sum_mass[0] += sum_mass[i];
        total_w[0] += total_w[i];
    }
    if(total_w[0] != 0.0)
        sum_mass[0] /= float(total_w[0]);
    return sum_mass[0];
}



// ===========================================================================
// Global arithmetic operators for TIPL-like containers
// ===========================================================================

namespace detail{

template<class...>
using void_t = void;

template<typename T,typename = void>
struct is_array_like : std::false_type {};

template<typename T>
struct is_array_like<T,void_t<
    typename std::decay<T>::type::value_type,
    typename std::decay<T>::type::iterator,
    decltype(std::declval<T&>()[size_t(0)]),
    decltype(std::declval<T&>().size())
> > : std::integral_constant<bool,
    !std::is_arithmetic<typename std::decay<T>::type>::value &&
    std::is_convertible<
        decltype(std::declval<T&>()[size_t(0)]),
        typename std::decay<T>::type::value_type
    >::value> {};


template<typename T>
using enable_array_like = std::enable_if_t<is_array_like<T>::value,int>;

template<typename T>
using enable_mutable_array_like = std::enable_if_t<
    is_array_like<T>::value &&
    !std::is_const<typename std::remove_reference<T>::type>::value,int>;

template<typename T>
using enable_scalar = std::enable_if_t<std::is_arithmetic<typename std::decay<T>::type>::value,int>;

}

template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T&& operator+=(T&& lhs,const U& rhs){add(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T&& operator-=(T&& lhs,const U& rhs){minus(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T&& operator*=(T&& lhs,const U& rhs){multiply(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T&& operator/=(T&& lhs,const U& rhs){divide(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T&& operator+=(T&& lhs,U rhs){add_constant(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T&& operator-=(T&& lhs,U rhs){minus_constant(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T&& operator*=(T&& lhs,U rhs){multiply_constant(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_mutable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T&& operator/=(T&& lhs,U rhs){divide_constant(lhs,rhs);return std::forward<T>(lhs);}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T operator+(T lhs,const U& rhs){lhs += rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T operator-(T lhs,const U& rhs){lhs -= rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T operator*(T lhs,const U& rhs){lhs *= rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_array_like<U> = 0>
T operator/(T lhs,const U& rhs){lhs /= rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T operator+(T lhs,U rhs){lhs += rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T operator-(T lhs,U rhs){lhs -= rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T operator*(T lhs,U rhs){lhs *= rhs;return lhs;}
template<typename T,typename U,detail::enable_array_like<T> = 0,detail::enable_scalar<U> = 0>
T operator/(T lhs,U rhs){lhs /= rhs;return lhs;}
template<typename U,typename T,detail::enable_scalar<U> = 0,detail::enable_array_like<T> = 0>
T operator+(U lhs,T rhs){rhs += lhs;return rhs;}
template<typename U,typename T,detail::enable_scalar<U> = 0,detail::enable_array_like<T> = 0>
T operator-(U lhs,T rhs){minus_by_constant(rhs,lhs);return rhs;}
template<typename U,typename T,detail::enable_scalar<U> = 0,detail::enable_array_like<T> = 0>
T operator*(U lhs,T rhs){rhs *= lhs;return rhs;}
template<typename U,typename T,detail::enable_scalar<U> = 0,detail::enable_array_like<T> = 0>
T operator/(U lhs,T rhs){divide_by_constant(rhs,lhs);return rhs;}



}
#endif
