/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// nr_protocol.h -- what the game and the neural rendering daemon of the macOS
// build (rtquake-nr, a program that is kept outside this repository) say to each
// other.
//
// The daemon holds NVIDIA's DLSS 5 neural rendering network, and the DLSS frame
// generation network when it was given its weights, on the Apple GPU (MLX-DLSS).
// The game is its client: one connection on a Unix domain socket for as long as
// rt_nr or rt_fg_dlss is on, a request and a reply for every frame.  The pixels
// do not go through the socket: the game creates a POSIX shared memory object,
// names it in its first request, and both sides map it; a request says where in
// it the pictures lie.
//
// All fields are little endian 32-bit words.  The daemon reads the same layout
// by offset; change both together and raise NRQ_VERSION.

#ifndef NR_PROTOCOL_H
#define NR_PROTOCOL_H

#include <stdint.h>

#define NRQ_MAGIC			0x3151524Eu		// 'NRQ1'
#define NRQ_VERSION			1
#define NRQ_SOCKET			"/tmp/nr_rtquake.sock"	// or what NR_LAYER_SOCKET names

// request kinds
#define NRQ_HELLO			1		// a[0] version, a[1] bytes of the shared memory object, a[2] length of its name, which follows the request
#define NRQ_FRAME			2		// neural rendering of one picture
#define NRQ_GENERATE		3		// frame generation: the pictures between the previous picture and this one

// NRQ_FRAME
//   a[0]  flags (NRQ_F_*)
//   a[1]  width, a[2] height of the picture; a[3] its offset in the shared memory (B8G8R8A8, width * 4 bytes a row)
//   a[4]  width, a[5] height of the motion vectors; a[6] their offset (two half floats a pixel: where the point of
//         a pixel was in the previous frame minus where it is now, in pixels of this buffer)
//   a[7]  offset of the answer (B8G8R8A8, the size of the picture)
//   a[8]  intensity (float): how much of the network's change is applied, 0 to 2
//   a[9]  profile: 0 standard, 1 natural, 2 cinematic, 3 neutral
//   a[10] detail strength (float), a[11] colour strength (float): 1 = as the network made it
#define NRQ_F_RESET			1		// the picture has nothing to do with the one before it (a new map, a teleporter, a pause)
#define NRQ_F_MOTION		2		// motion vectors are there

// NRQ_GENERATE
//   a[0]  flags (NRQ_G_*)
//   a[1]  width, a[2] height of the picture; a[3] its offset (B8G8R8A8)
//   a[4]  number of pictures to generate between the previous picture and this one (1 to 15), evenly spaced in time
//   a[5]  offset of the first generated picture; the others follow it
#define NRQ_G_RESET			1		// there is no previous picture: this one is only remembered

typedef struct nrq_request_s
{
	uint32_t	magic;
	uint32_t	kind;
	uint32_t	a[14];
} nrq_request_t;			// 64 bytes

// reply status
#define NRQ_OK				0
#define NRQ_ERR_PROTOCOL	1		// a request the daemon does not understand
#define NRQ_ERR_MEMORY		2		// the shared memory could not be mapped, or a picture does not lie inside it
#define NRQ_ERR_MODEL		3		// the network for this request is not loaded
#define NRQ_ERR_RENDER		4		// the network failed (the daemon's log says why)

// capabilities (b[0] of the reply to NRQ_HELLO)
#define NRQ_CAP_NR			1		// the neural rendering network is loaded
#define NRQ_CAP_FG			2		// the frame generation network is loaded

typedef struct nrq_reply_s
{
	uint32_t	magic;
	uint32_t	status;
	float		ms[4];		// NRQ_FRAME: in all, picture and motion in, the network, picture out; NRQ_GENERATE: in all, in, the network, out
	uint32_t	b[2];		// NRQ_HELLO: capabilities, blocks of the neural rendering network; NRQ_GENERATE: pictures generated
} nrq_reply_t;				// 32 bytes

#endif
