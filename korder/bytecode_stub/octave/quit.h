/* Octave's OCTAVE_QUIT checks for a pending interrupt; there is none to check outside Octave. */
#ifndef PYDYN_BYTECODE_QUIT_H
#define PYDYN_BYTECODE_QUIT_H
#define OCTAVE_QUIT ((void) 0)
#endif
