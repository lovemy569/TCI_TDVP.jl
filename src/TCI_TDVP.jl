module TCI_TDVP

export run_tci, run_itensor, run_TEBD,
       run_ArrayTCI, run_ArrayITensor#, run_grid

include("CentralSpinTCI.jl")
include("CentralSpinITensor.jl")
include("CentralSpinTEBD.jl")
include("SpinArrayTCI.jl")
include("SpinArrayITensor.jl")
# include("grid.jl")

import .CentralSpinTCI
import .CentralSpinITensor
import .CentralSpinTEBD
import .SpinArrayTCI
import .SpinArrayITensor
# import .grid

const run_tci          = CentralSpinTCI.run_simulation
const run_itensor      = CentralSpinITensor.run_itensor_tdvp
const run_TEBD         = CentralSpinTEBD.run_itensor_tebd
const run_ArrayTCI     = SpinArrayTCI.run_simulation
const run_ArrayITensor = SpinArrayITensor.run_itensor
# const run_grid         = grid.run_ArrayGrid

end # module


