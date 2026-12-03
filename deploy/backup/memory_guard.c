#define _GNU_SOURCE
#include <sys/prctl.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>

__attribute__((constructor)) static void protect_plaintext(void) {
    struct rlimit zero = {0, 0};
    if (setrlimit(RLIMIT_CORE, &zero))
        _exit(119);
    int fd = open("/proc/self/coredump_filter", O_WRONLY | O_CLOEXEC);
    if (fd < 0 || write(fd, "0", 1) != 1)
        _exit(119);
    close(fd);
    if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0))
        _exit(119);
}
