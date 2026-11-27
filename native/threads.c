#include "cpu.h"
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

typedef struct {
    int index;
    void (*work)(int, void *);
    void *context;
} Task;

#ifdef _WIN32
static DWORD WINAPI start(void *arg) {
#else
static void *start(void *arg) {
#endif
    Task *task = arg;
    task->work(task->index, task->context);
    return 0;
}

void run_four_threads(void (*work)(int, void *), void *context) {
    Task tasks[4];
#ifdef _WIN32
    HANDLE threads[4];
#else
    pthread_t threads[4];
#endif
    for (int i = 0; i < 4; ++i) {
        tasks[i] = (Task){i, work, context};
#ifdef _WIN32
        threads[i] = CreateThread(NULL, 0, start, &tasks[i], 0, NULL);
        if (!threads[i]) goto failed;
#else
        if (pthread_create(&threads[i], NULL, start, &tasks[i])) goto failed;
#endif
    }
    for (int i = 0; i < 4; ++i) {
#ifdef _WIN32
        if (WaitForSingleObject(threads[i], INFINITE) != WAIT_OBJECT_0) goto failed;
        CloseHandle(threads[i]);
#else
        if (pthread_join(threads[i], NULL)) goto failed;
#endif
    }
    return;
failed:
    fputs("Could not start or join a CPU worker thread.\n", stderr);
    exit(EXIT_FAILURE);
}
