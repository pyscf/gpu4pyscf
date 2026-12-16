add_library(rys SHARED rsh_rys_roots.cu)
set_target_properties(rys PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})
gpu4pyscf_configure_gpu_target(rys)
