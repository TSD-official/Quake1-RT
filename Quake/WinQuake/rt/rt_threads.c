/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_threads.c -- persistent worker pool with a work-stealing parallel for

#include "rt_local.h"

#ifdef _WIN32

#include <windows.h>

static struct
{
	HANDLE				*threads;
	int					count;			// worker threads (main thread participates as thread 0)
	SRWLOCK				lock;
	CONDITION_VARIABLE	cv;
	volatile LONG		generation;
	volatile LONG		next;
	volatile LONG		active;
	volatile LONG		quit;
	int					total;
	rt_job_fn			fn;
	void				*user;
} pool;

static void run_jobs (int thread)
{
	for (;;)
	{
		LONG i = InterlockedIncrement (&pool.next) - 1;
		if (i >= pool.total)
			break;
		pool.fn ((int)i, thread, pool.user);
	}
}

static DWORD WINAPI worker_main (LPVOID arg)
{
	int		thread = (int)(intptr_t)arg;
	LONG	seen = 0;

	for (;;)
	{
		AcquireSRWLockExclusive (&pool.lock);
		while (pool.generation == seen && !pool.quit)
			SleepConditionVariableSRW (&pool.cv, &pool.lock, INFINITE, 0);
		seen = pool.generation;
		ReleaseSRWLockExclusive (&pool.lock);
		if (pool.quit)
			break;
		run_jobs (thread);
		if (InterlockedDecrement (&pool.active) == 0)
			WakeByAddressAll ((void *)&pool.active);
	}
	return 0;
}

void RT_ThreadsInit (int count)
{
	int		i;
	SYSTEM_INFO si;

	RT_ThreadsShutdown ();
	if (count <= 0)
	{
		GetSystemInfo (&si);
		count = (int)si.dwNumberOfProcessors;
	}
	if (count < 1) count = 1;
	if (count > 128) count = 128;

	InitializeSRWLock (&pool.lock);
	InitializeConditionVariable (&pool.cv);
	pool.generation = 0;
	pool.quit = 0;
	pool.count = count;
	pool.threads = (HANDLE *)calloc (count, sizeof(HANDLE));
	for (i=1 ; i<count ; i++)
	{
		pool.threads[i] = CreateThread (NULL, 1024*1024, worker_main, (LPVOID)(intptr_t)i, 0, NULL);
		if (!pool.threads[i])
		{
			pool.count = i;
			break;
		}
	}
}

void RT_ThreadsShutdown (void)
{
	int		i;

	if (!pool.threads)
		return;
	AcquireSRWLockExclusive (&pool.lock);
	pool.quit = 1;
	WakeAllConditionVariable (&pool.cv);
	ReleaseSRWLockExclusive (&pool.lock);
	for (i=1 ; i<pool.count ; i++)
	{
		if (pool.threads[i])
		{
			WaitForSingleObject (pool.threads[i], 2000);
			CloseHandle (pool.threads[i]);
		}
	}
	free (pool.threads);
	pool.threads = NULL;
	pool.count = 0;
}

int RT_ThreadCount (void)
{
	return pool.count ? pool.count : 1;
}

void RT_ParallelFor (int count, rt_job_fn fn, void *user)
{
	int		i;

	if (count <= 0)
		return;
	if (pool.count <= 1 || count == 1)
	{
		for (i=0 ; i<count ; i++)
			fn (i, 0, user);
		return;
	}

	pool.fn = fn;
	pool.user = user;
	pool.total = count;
	pool.next = 0;
	pool.active = pool.count - 1;

	AcquireSRWLockExclusive (&pool.lock);
	pool.generation++;
	WakeAllConditionVariable (&pool.cv);
	ReleaseSRWLockExclusive (&pool.lock);

	run_jobs (0);

	for (;;)
	{
		LONG a = pool.active;
		if (a == 0)
			break;
		WaitOnAddress ((void *)&pool.active, &a, sizeof(a), INFINITE);
	}
}

#else	// !_WIN32: the same pool on POSIX threads (the macOS build)

#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <unistd.h>

static struct
{
	pthread_t			*threads;
	int					count;			// worker threads (main thread participates as thread 0)
	pthread_mutex_t		lock;
	pthread_cond_t		cv;				// the workers wait here for a generation
	pthread_cond_t		done;			// the caller waits here for the workers
	int					generation;
	atomic_int			next;
	atomic_int			active;
	int					quit;
	int					total;
	rt_job_fn			fn;
	void				*user;
} pool;

static void run_jobs (int thread)
{
	for (;;)
	{
		int i = atomic_fetch_add_explicit (&pool.next, 1, memory_order_relaxed);
		if (i >= pool.total)
			break;
		pool.fn (i, thread, pool.user);
	}
}

static void *worker_main (void *arg)
{
	int		thread = (int)(intptr_t)arg;
	int		seen = 0;

	// the tracer's threads belong on the performance cores
	pthread_set_qos_class_self_np (QOS_CLASS_USER_INTERACTIVE, 0);

	for (;;)
	{
		pthread_mutex_lock (&pool.lock);
		while (pool.generation == seen && !pool.quit)
			pthread_cond_wait (&pool.cv, &pool.lock);
		seen = pool.generation;
		pthread_mutex_unlock (&pool.lock);
		if (pool.quit)
			break;
		run_jobs (thread);
		if (atomic_fetch_sub (&pool.active, 1) == 1)
		{
			pthread_mutex_lock (&pool.lock);
			pthread_cond_signal (&pool.done);
			pthread_mutex_unlock (&pool.lock);
		}
	}
	return NULL;
}

void RT_ThreadsInit (int count)
{
	int				i;
	pthread_attr_t	attr;

	RT_ThreadsShutdown ();
	if (count <= 0)
		count = (int)sysconf (_SC_NPROCESSORS_ONLN);
	if (count < 1) count = 1;
	if (count > 128) count = 128;

	pthread_mutex_init (&pool.lock, NULL);
	pthread_cond_init (&pool.cv, NULL);
	pthread_cond_init (&pool.done, NULL);
	pool.generation = 0;
	pool.quit = 0;
	pool.count = count;
	pool.threads = (pthread_t *)calloc (count, sizeof(pthread_t));
	pthread_attr_init (&attr);
	pthread_attr_setstacksize (&attr, 1024*1024);
	for (i=1 ; i<count ; i++)
	{
		if (pthread_create (&pool.threads[i], &attr, worker_main, (void *)(intptr_t)i))
		{
			pool.count = i;
			break;
		}
	}
	pthread_attr_destroy (&attr);
}

void RT_ThreadsShutdown (void)
{
	int		i;

	if (!pool.threads)
		return;
	pthread_mutex_lock (&pool.lock);
	pool.quit = 1;
	pthread_cond_broadcast (&pool.cv);
	pthread_mutex_unlock (&pool.lock);
	for (i=1 ; i<pool.count ; i++)
		pthread_join (pool.threads[i], NULL);
	free (pool.threads);
	pool.threads = NULL;
	pool.count = 0;
	pthread_mutex_destroy (&pool.lock);
	pthread_cond_destroy (&pool.cv);
	pthread_cond_destroy (&pool.done);
}

int RT_ThreadCount (void)
{
	return pool.count ? pool.count : 1;
}

void RT_ParallelFor (int count, rt_job_fn fn, void *user)
{
	int		i;

	if (count <= 0)
		return;
	if (pool.count <= 1 || count == 1)
	{
		for (i=0 ; i<count ; i++)
			fn (i, 0, user);
		return;
	}

	pool.fn = fn;
	pool.user = user;
	pool.total = count;
	atomic_store (&pool.next, 0);
	atomic_store (&pool.active, pool.count - 1);

	pthread_mutex_lock (&pool.lock);
	pool.generation++;
	pthread_cond_broadcast (&pool.cv);
	pthread_mutex_unlock (&pool.lock);

	run_jobs (0);

	// the workers finish their last jobs within microseconds of this thread: look a
	// few times before going to sleep for them
	for (i=0 ; i<2000 && atomic_load_explicit (&pool.active, memory_order_relaxed) ; i++)
		;
	pthread_mutex_lock (&pool.lock);
	while (atomic_load (&pool.active))
		pthread_cond_wait (&pool.done, &pool.lock);
	pthread_mutex_unlock (&pool.lock);
}

#endif	// _WIN32
