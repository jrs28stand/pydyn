/* This file is part of pydyn.  Copyright (C) 2026; GPL-3.0-or-later.
 *
 * new[] and delete[] of Dynare's k-order library (korder/build.sh gives its object files these names in place of the standard ones).
 * The library makes an array of a few integers for every index of a tensor: a quarter of its time went to malloc and free.  Blocks up
 * to 256 bytes come from a list per thread here.  Every block has 16 bytes in front of it that say which list it belongs to (0: malloc),
 * so a block may be freed by another thread.  A thread that ends leaves its lists to the others. */
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <new>

namespace
{
constexpr std::size_t unit {16}, classes {16}, chunk {1 << 16};
struct Node
{
  Node* next;
};
struct Lists
{
  Node* head[classes + 1];
  char *cur, *end;
  bool known;
};
thread_local Lists mine;
std::mutex mut;
Node* left[classes + 1]; // of the threads that have ended (protected by mut)

struct AtExit
{
  ~AtExit()
  {
    std::lock_guard<std::mutex> lk {mut};
    for (std::size_t c {1}; c <= classes; c++)
      while (Node* x {mine.head[c]})
        {
          mine.head[c] = x->next;
          x->next = left[c];
          left[c] = x;
        }
  }
};

void*
refill(Lists& t, std::size_t c)
{
  if (!t.known)
    {
      static thread_local AtExit at_exit;
      (void)at_exit;
      t.known = true;
    }
  {
    std::lock_guard<std::mutex> lk {mut};
    if (Node* x {left[c]})
      {
        t.head[c] = x->next;
        left[c] = nullptr;
        return x;
      }
  }
  std::size_t b {(c + 1) * unit};
  if (static_cast<std::size_t>(t.end - t.cur) < b)
    {
      t.cur = static_cast<char*>(std::malloc(chunk));
      if (!t.cur)
        {
          t.end = nullptr;
          throw std::bad_alloc {};
        }
      t.end = t.cur + chunk;
    }
  char* p {t.cur};
  t.cur += b;
  *reinterpret_cast<std::size_t*>(p) = c;
  return p + unit;
}
}

extern "C" void*
pydyn_new_array(std::size_t n)
{
  std::size_t c {(n + unit - 1) / unit};
  if (c == 0)
    c = 1;
  if (c > classes)
    {
      char* p {n < static_cast<std::size_t>(-1) / 2 ? static_cast<char*>(std::malloc(n + unit)) : nullptr};
      if (!p)
        throw std::bad_alloc {};
      *reinterpret_cast<std::size_t*>(p) = 0;
      return p + unit;
    }
  Lists& t {mine};
  if (Node* x {t.head[c]})
    {
      t.head[c] = x->next;
      return x;
    }
  return refill(t, c);
}

extern "C" void
pydyn_delete_array(void* q) noexcept
{
  if (!q)
    return;
  std::size_t c {*reinterpret_cast<std::size_t*>(static_cast<char*>(q) - unit)};
  if (c == 0)
    {
      std::free(static_cast<char*>(q) - unit);
      return;
    }
  Lists& t {mine};
  Node* x {static_cast<Node*>(q)};
  x->next = t.head[c];
  t.head[c] = x;
}

extern "C" void
pydyn_delete_array_sized(void* q, std::size_t) noexcept
{
  pydyn_delete_array(q);
}
