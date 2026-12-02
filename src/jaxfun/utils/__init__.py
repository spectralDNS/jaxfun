from .common import (
    JAX_FUNCTION_BY_NAME as JAX_FUNCTION_BY_NAME,
    Domain as Domain,
    diff as diff,
    diffx as diffx,
    jacn as jacn,
    lambdify as lambdify,
    matmat as matmat,
    reverse_dict as reverse_dict,
    tosparse as tosparse,
    ulp as ulp,
)
from .fastgl import leggauss as leggauss
from .hdf5file import HDF5File as HDF5File, xdmf_from_hdf5 as xdmf_from_hdf5
from .sympy_factoring import (
    drop_time_argument as drop_time_argument,
    get_time_independent as get_time_independent,
    normalize_explicit as normalize_explicit,
    separate_time as separate_time,
    separate_time_in_angles as separate_time_in_angles,
    split_linear_couplings as split_linear_couplings,
    split_linear_nonlinear_terms as split_linear_nonlinear_terms,
    split_time_derivative_terms as split_time_derivative_terms,
)
