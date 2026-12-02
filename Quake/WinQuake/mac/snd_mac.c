/*
Copyright (C) 1996-1997 Id Software, Inc.
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

See the GNU General Public License for more details.
*/
// snd_mac.c -- sound output of the macOS build: Core Audio
//
// The mixer (snd_dma.c, snd_mix.c) paints into a ring buffer some way ahead of
// the play position, as it does for DirectSound.  Here the ring buffer is plain
// memory, and the default output unit of Core Audio takes its samples from it:
// the render callback, on the audio thread, copies what the device asks for and
// moves the play position on.  The unit converts from the mixer's format
// (11025 Hz, 16 bit, stereo; -sndspeed <rate> for another rate) to the device's.

#include <AudioToolbox/AudioToolbox.h>
#include <stdatomic.h>

#include "quakedef.h"
#include "macquake.h"

#define BUFFER_SAMPLES		32768		// mono samples in the ring buffer (a power of two): 1.5 s at 11025 Hz stereo

static AudioUnit		snd_unit;
static qboolean			snd_running;
static dma_t			snd_dma;
static short			snd_buffer[BUFFER_SAMPLES];
static _Atomic unsigned	snd_position;		// play position in the ring buffer, in mono samples

extern int				snd_blocked;

static OSStatus SNDDMA_Render (void *ref, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *stamp,
	UInt32 bus, UInt32 frames, AudioBufferList *io)
{
	short		*out = (short *)io->mBuffers[0].mData;
	unsigned	count = io->mBuffers[0].mDataByteSize / sizeof(short);
	unsigned	pos = atomic_load_explicit (&snd_position, memory_order_relaxed);
	unsigned	first;

	if (snd_blocked > 0)
	{
		// the mixer is not painting: silence, and the play position stays where it is
		memset (out, 0, count * sizeof(short));
		return noErr;
	}

	while (count > 0)
	{
		first = BUFFER_SAMPLES - pos;
		if (first > count)
			first = count;
		memcpy (out, snd_buffer + pos, first * sizeof(short));
		out += first;
		count -= first;
		pos = (pos + first) & (BUFFER_SAMPLES - 1);
	}
	atomic_store_explicit (&snd_position, pos, memory_order_relaxed);
	return noErr;
}

/*
==================
SNDDMA_Init

Try to find a sound device to mix for.
Returns false if nothing is found.
==================
*/
qboolean SNDDMA_Init (void)
{
	AudioComponentDescription	desc;
	AudioComponent				comp;
	AudioStreamBasicDescription	fmt;
	AURenderCallbackStruct		cb;
	int							i, speed = 11025;

	if ((i = COM_CheckParm ("-sndspeed")) && i < com_argc-1)
		speed = Q_atoi (com_argv[i+1]);
	if (speed < 8000 || speed > 96000)
		speed = 11025;

	memset (&desc, 0, sizeof(desc));
	desc.componentType = kAudioUnitType_Output;
	desc.componentSubType = kAudioUnitSubType_DefaultOutput;
	desc.componentManufacturer = kAudioUnitManufacturer_Apple;
	comp = AudioComponentFindNext (NULL, &desc);
	if (!comp || AudioComponentInstanceNew (comp, &snd_unit) != noErr)
	{
		Con_SafePrintf ("Core Audio: no default output unit\n");
		return false;
	}

	memset (&fmt, 0, sizeof(fmt));
	fmt.mSampleRate = speed;
	fmt.mFormatID = kAudioFormatLinearPCM;
	fmt.mFormatFlags = kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked | kAudioFormatFlagsNativeEndian;
	fmt.mChannelsPerFrame = 2;
	fmt.mBitsPerChannel = 16;
	fmt.mBytesPerFrame = 4;
	fmt.mFramesPerPacket = 1;
	fmt.mBytesPerPacket = 4;

	cb.inputProc = SNDDMA_Render;
	cb.inputProcRefCon = NULL;

	if (AudioUnitSetProperty (snd_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fmt, sizeof(fmt)) != noErr
		|| AudioUnitSetProperty (snd_unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof(cb)) != noErr
		|| AudioUnitInitialize (snd_unit) != noErr)
	{
		Con_SafePrintf ("Core Audio: the output unit does not take %i Hz 16 bit stereo\n", speed);
		AudioComponentInstanceDispose (snd_unit);
		snd_unit = NULL;
		return false;
	}

	memset (snd_buffer, 0, sizeof(snd_buffer));
	atomic_store (&snd_position, 0);

	shm = &snd_dma;
	shm->splitbuffer = 0;
	shm->channels = 2;
	shm->samplebits = 16;
	shm->speed = speed;
	shm->samples = BUFFER_SAMPLES;
	shm->samplepos = 0;
	shm->soundalive = true;
	shm->gamealive = true;
	shm->submission_chunk = 1;
	shm->buffer = (unsigned char *)snd_buffer;

	if (AudioOutputUnitStart (snd_unit) != noErr)
	{
		Con_SafePrintf ("Core Audio: the output unit did not start\n");
		AudioUnitUninitialize (snd_unit);
		AudioComponentInstanceDispose (snd_unit);
		snd_unit = NULL;
		shm = NULL;
		return false;
	}
	snd_running = true;
	Con_SafePrintf ("Core Audio: %i Hz, 16 bit, stereo\n", speed);
	return true;
}

/*
==============
SNDDMA_GetDMAPos

return the current sample position (in mono samples read)
inside the recirculating dma buffer, so the mixing code will know
how many sample are required to fill it up.
===============
*/
int SNDDMA_GetDMAPos (void)
{
	if (!snd_running)
		return 0;
	shm->samplepos = (int)atomic_load_explicit (&snd_position, memory_order_relaxed);
	return shm->samplepos;
}

/*
==============
SNDDMA_Submit

Send sound to device if buffer isn't really the dma buffer
===============
*/
void SNDDMA_Submit (void)
{
}

/*
==============
SNDDMA_Shutdown
===============
*/
void SNDDMA_Shutdown (void)
{
	if (!snd_running)
		return;
	snd_running = false;
	AudioOutputUnitStop (snd_unit);
	AudioUnitUninitialize (snd_unit);
	AudioComponentInstanceDispose (snd_unit);
	snd_unit = NULL;
}

/*
==================
S_BlockSound / S_UnblockSound
==================
*/
void S_BlockSound (void)
{
	snd_blocked++;
}

void S_UnblockSound (void)
{
	snd_blocked--;
}
