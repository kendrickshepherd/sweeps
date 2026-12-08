#pragma once
// static_vector uses std::launder without including <new>; libc++ from SDK 26.5 no longer provides it transitively.
#include <new>
#include <ecpp/static_vector.hpp>

template<typename T, size_t MAX_SIZE>
using SmallVector = ecpp::static_vector<T, MAX_SIZE>;