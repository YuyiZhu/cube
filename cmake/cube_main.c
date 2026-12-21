/* Linux entry point. Internal workers re-execute this same ELF via sys.executable. */
#include <Python.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

PyMODINIT_FUNC PyInit_cli(void);
PyMODINIT_FUNC PyInit_runner(void);

static void check(PyStatus status) {
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
}

int main(int argc, char **argv) {
    char executable[PATH_MAX], home[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", executable, sizeof executable);
    if (n <= 0 || n >= (ssize_t)sizeof executable) return 1;
    executable[n] = 0;
    if (snprintf(home, sizeof home, "%.*s/../libexec/cube",
                 (int)(strrchr(executable, '/') - executable), executable) >= (int)sizeof home)
        return 1;

    char cuda[PATH_MAX];
    if (snprintf(cuda, sizeof cuda, "%s/lib/python3.11/site-packages/nvidia/cuda_runtime", home)
        < (int)sizeof cuda && access(cuda, F_OK) == 0) {
        setenv("CUDA_PATH", cuda, 1);
        setenv("CUDA_HOME", cuda, 1);
    }
    if (PyImport_AppendInittab("cube.workflow.cli", PyInit_cli) < 0 ||
        PyImport_AppendInittab("cube.workflow.runner", PyInit_runner) < 0)
        return 1;
    PyConfig cfg;
    PyConfig_InitIsolatedConfig(&cfg);
    cfg.install_signal_handlers = 1;
    cfg.write_bytecode = 0;
    cfg.parse_argv = 0;
    check(PyConfig_SetBytesString(&cfg, &cfg.home, home));
    check(PyConfig_SetBytesString(&cfg, &cfg.executable, executable));
    check(PyConfig_SetBytesString(&cfg, &cfg.program_name, executable));
    check(PyConfig_SetBytesArgv(&cfg, argc, argv));
    if (argc > 2 && !strcmp(argv[1], "-m") && !strncmp(argv[2], "cube.", 5)) {
        /* PySCF reads __main__.__file__ as text when creating a log. Keep
           the real __main__ fileless when running a bytecode worker. */
        check(PyConfig_SetString(&cfg, &cfg.run_command,
            L"import runpy, sys\nsys.argv = sys.argv[2:]\n"
            L"runpy.run_module(sys.argv[0], run_name='__main__')\n"));
    } else if (argc > 1 && !strcmp(argv[1], "-c")) {
        /* Multiprocessing bootstrap commands. */
        cfg.parse_argv = 1;
    } else {
        check(PyConfig_SetString(&cfg, &cfg.run_command, L"import _cube_entry\n"));
    }
    check(Py_InitializeFromConfig(&cfg));
    PyConfig_Clear(&cfg);
    return Py_RunMain();
}
