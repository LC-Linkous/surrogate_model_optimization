#! /usr/bin/python3

##--------------------------------------------------------------------\
#   surrogate_model_optimization
#   './surrogate_model_optimization/src/optimizers/surrogate_qea.py'
#   Gate-based quantum-INSPIRED optimizer (QEA lineage: Han & Kim, 2002,
#       with qubit-rotation search). Pure NumPy. No Qiskit.
#
#       This class has been built on the pso_basic 'swarm' template so it
#       drops into the same AntennaCAT driver / configs_F / objective-
#       function ecosystem. The classical position+velocity update of PSO
#       is replaced by a quantum register update:
#
#           H = Hadamard  -> initialization into equal superposition
#           R(theta)      -> rotation toward the better of {Pb, Gb} (search)
#           measurement   -> collapse each qubit to a classical bit
#           decode        -> map the bitstring into [lbound, ubound]
#
#       The population is represented as INDEPENDENT single qubits, an
#       (NO_OF_REGISTERS, input_size * BITS_PER_VAR, 2) amplitude array.
#       We deliberately do NOT form the full 2^n tensor product -- that
#       simplification is exactly what makes this tractable in NumPy and
#       is the whole point of the 'inspired' approach.
#
#       NOTE: distinct method from pso_quantum, which is QPSO (a delta-
#       potential-well SAMPLING rule with no gates). This repo is the
#       gate-based lineage.
#
#       opt_df contains class-specific tuning parameters:
#           NO_OF_REGISTERS : int
#           BOUNDARY        : int. 1=random, 2=reflecting, 3=absorbing, 4=invisible
#           BITS_PER_VAR    : int.   decode resolution per input dimension
#           DELTA_THETA     : float. base rotation angle (radians), annealed
#
#       This file has had some AI clean up as I'm enforcing standardization on the optimizer set.
#       All mistakes are human, and might be caught in the next revision.
#
#   Author(s): Lauren Linkous, Jonathan Lundquist
#   Last update: June 27, 2026
##--------------------------------------------------------------------\

import numpy as np
from numpy.random import Generator, MT19937
import sys
# overflow, divide-by-zero and invalid values are raised so that they can be caught.
# underflow only rounds a tiny number to 0, so it is not treated as an error
np.seterr(all='raise', under='ignore')

class qea:
    # arguments should take the form:
    # qea([[float, float, ...]], [[float, float, ...]], [[float, ...]], float, int,
    # func, func,
    # dataFrame,
    # class obj,
    # bool, [int, int, ...],
    # int)
    #
    # opt_df contains class-specific tuning parameters
    # NO_OF_REGISTERS: int
    # boundary: int. 1 = random, 2 = reflecting, 3 = absorbing,   4 = invisible
    # BITS_PER_VAR: int
    # DELTA_THETA: float
    #

    def __init__(self,  lbound, ubound, targets, E_TOL, maxit,
                 obj_func, constr_func,
                 opt_df,
                 parent=None,
                 evaluate_threshold=False, obj_threshold=None,
                 useSurrogateModel=False, surrogateOptimizer=None,
                 decimal_limit = 4):

        # Optional parent class func call to write out values that trigger constraint issues
        self.parent = parent
        # vars for using surrogate model
        self.useSurrogateModel = useSurrogateModel # bool for if using surrogate model
        self.surrogateOptimizer = surrogateOptimizer     # pass in the class for the surrogate model
                                                   # optimizer. this is configured as needed
        self.proposal = None      # location proposed by the surrogate model, waiting to be evaluated

        self.number_decimals = int(decimal_limit)  # limit the number of decimals
                                              # used in cases where real life has limitations on resolution

        #evaluation method for targets
        # True: Evaluate as true targets
        # False: Evaluate as thesholds based on information in obj_threshold
        if evaluate_threshold==False:
            self.evaluate_threshold = False
            self.obj_threshold = None

        else:
            if not(len(obj_threshold) == len(targets)):
                self.debug_message_printout("WARNING: THRESHOLD option selected.  +\
                Dimensions for THRESHOLD do not match TARGET array. Defaulting to TARGET search.")
                self.evaluate_threshold = False
                self.obj_threshold = None
            else:
                self.evaluate_threshold = evaluate_threshold #bool
                self.obj_threshold = np.array(obj_threshold).reshape(-1, 1) #np.array

        #unpack the opt_df standardized vals
        NO_OF_REGISTERS = int(opt_df['NO_OF_REGISTERS'][0])
        boundary = int(opt_df['BOUNDARY'][0])
        bits_per_var = int(opt_df['BITS_PER_VAR'][0])
        delta_theta = float(opt_df['DELTA_THETA'][0])

        # optimizer init:
        heightl = np.shape(lbound)[0]
        widthl = np.shape(lbound)[1]
        heightu = np.shape(ubound)[0]
        widthu = np.shape(ubound)[1]

        lbound = np.array(lbound[0])
        ubound = np.array(ubound[0])

        self.rng = Generator(MT19937())

        if ((heightl > 1) and (widthl > 1)) \
           or ((heightu > 1) and (widthu > 1)) \
           or (heightu != heightl) \
           or (widthl != widthu):

            if self.parent == None:
                pass
            else:
                self.debug_message_printout("Error lbound and ubound must be 1xN-dimensional \
                                                        arrays  with the same length")

        else:

            if heightl == 1:
                lbound = lbound

            if heightu == 1:
                ubound = ubound

            self.lbound = lbound
            self.ubound = ubound

            # ---- gate definitions (literal matrices) ----
            # Hadamard: puts a qubit into equal superposition.
            self.H = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0],
                                                      [1.0, -1.0]])

            # ---- quantum register geometry ----
            self.input_size = len(lbound)
            self.bits_per_var = bits_per_var
            self.delta_theta = delta_theta
            self.n_qubits = self.input_size * self.bits_per_var

            # decode helpers: binary -> integer -> unit interval
            self._decode_w = (2.0 ** np.arange(self.bits_per_var - 1, -1, -1))
            self._decode_norm = (2.0 ** self.bits_per_var) - 1.0

            # amplitude register: (registers, n_qubits, 2)
            # start every qubit at |0> = [1, 0], then apply Hadamard so each
            # becomes [1/sqrt2, 1/sqrt2] -- a fair 50/50 measurement.
            Q = np.zeros((NO_OF_REGISTERS, self.n_qubits, 2))
            Q[:, :, 0] = 1.0
            self.Q = Q @ self.H.T

            # measure once to seed the classical position array M
            self.M = self._measure_and_decode()

            '''
            self.Q                      : Amplitude register. (registers, n_qubits, 2)
            self.H                      : Hadamard gate (2x2), used for init.
            self.M                      : An array of current (decoded) register locations.
            self.bits_per_var           : Decode resolution per input dimension.
            self.delta_theta            : Base rotation angle (radians), annealed over the run.
            self.n_qubits               : Total qubits = input_size * bits_per_var.
            self.output_size            : An integer value for the output size of obj func
            self.input_size             : An integer value for the input size of obj func
            self.Active                 : An array indicating the activity status of each register.
            self.Gb                     : Global best position, initialized with a large value.
            self.F_Gb                   : Fitness value corresponding to the global best position.
            self.Pb                     : Personal best position for each register.
            self.F_Pb                   : Fitness value corresponding to the personal best position for each register.
            self.targets                : Target values for the optimization process.
            self.maxit                  : Maximum number of iterations.
            self.E_TOL                  : Error tolerance.
            self.obj_func               : Objective function to be optimized.
            self.constr_func            : Constraint function.
            self.iter                   : Current iteration count.
            self.current_register       : Index of the current register being evaluated.
            self.number_of_registers    : Total number of registers.
            self.allow_update           : Flag indicating whether to allow updates.
            self.boundary               : Boundary conditions for the optimization problem.
            self.Flist                  : List to store fitness values.
            self.Fvals                  : List to store fitness values.
            self.Mlast                  : Last location of register
            '''

            self.output_size = len(targets)
            self.Active = np.ones((NO_OF_REGISTERS))
            self.Gb = sys.maxsize*np.ones((1,self.input_size))
            self.F_Gb = sys.maxsize*np.ones((1,self.output_size))
            self.Pb = sys.maxsize*np.ones(np.shape(self.M))
            self.F_Pb = sys.maxsize*np.ones((NO_OF_REGISTERS,self.output_size))
            self.targets = np.array(targets).reshape(-1, 1)
            self.maxit = maxit
            self.E_TOL = E_TOL
            self.obj_func = obj_func
            self.constr_func = constr_func
            self.iter = 0
            self.current_register = 0
            self.number_of_registers = NO_OF_REGISTERS
            self.allow_update = 0
            self.boundary = boundary
            self.Flist = []
            self.Fvals = []
            # limit for the random search for a feasible location
            self.max_respawn_tries = 10000
            # the starting locations have to meet the constraints too
            for i in range(0, NO_OF_REGISTERS):
                self.random_bound(i)
            self.Mlast = 1*self.M[0]

            self.debug_message_printout("quantum register successfully initialized")

    # ------------------------------------------------------------------\
    #   QUANTUM CORE
    # ------------------------------------------------------------------\
    def _measure_qubit_bits(self):
        # collapse each qubit: bit = 0 with probability |alpha|^2, else 1.
        # returns shape (registers, n_qubits)
        prob0 = self.Q[:, :, 0] ** 2
        r = self.rng.random(prob0.shape)
        bits = (r >= prob0).astype(float)
        return bits

    def _decode_and_scale(self, bits):
        # bits: (rows, n_qubits) -> positions (rows, input_size) in [lbound, ubound]
        rows = np.shape(bits)[0]
        b = bits.reshape(rows, self.input_size, self.bits_per_var)
        ints = np.tensordot(b, self._decode_w, axes=([2], [0]))  # (rows, input_size)
        unit = ints / self._decode_norm                          # in [0, 1]
        variation = self.ubound - self.lbound
        pos = self.lbound + unit * variation
        return np.round(pos, self.number_decimals)

    def _measure_and_decode(self):
        return self._decode_and_scale(self._measure_qubit_bits())

    def _target_bits_for(self, register):
        # choose the attractor (global best if set, else personal best, else
        # the register's own current location) and encode it back into the
        # bitstring it decodes to, so rotations can steer toward it.
        gb_set = np.all(np.isfinite(self.Gb)) and (np.linalg.norm(self.F_Gb) < sys.maxsize)
        attractor = np.hstack(self.Gb) if gb_set else self.Pb[register]
        if not np.all(np.isfinite(attractor)):
            attractor = self.M[register]
        variation = self.ubound - self.lbound
        safe_var = np.where(variation == 0, 1.0, variation)  # guard zero-width dims
        unit = np.clip((attractor - self.lbound) / safe_var, 0.0, 1.0)
        ints = np.round(unit * self._decode_norm).astype(int)
        bits = np.zeros((self.input_size, self.bits_per_var))
        for d in range(self.input_size):
            val = int(ints[d])
            for k in range(self.bits_per_var):
                shift = self.bits_per_var - 1 - k
                bits[d, k] = (val >> shift) & 1
        return bits.reshape(-1)  # (n_qubits,)

    @staticmethod
    def _R(theta):
        # rotation gate
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])

    def rotate_toward_best(self, register):
        # gate-based search operator. For each qubit, compare its currently
        # most-probable bit to the attractor bit and rotate to push the
        # amplitude toward the attractor. The angle is ANNEALED (shrinks over
        # the run) so the register can fine-tune near a minimum instead of
        # overshooting on the discrete decode grid.
        current_bits = (self.Q[register, :, 0] ** 2 < 0.5).astype(float)
        target_bits = self._target_bits_for(register)

        frac = self.iter / max(self.maxit, 1)
        angle = self.delta_theta * (1.0 - 0.9 * frac)

        for j in range(self.n_qubits):
            tb = target_bits[j]
            cb = current_bits[j]
            if tb == cb:
                theta = 0.0
            elif tb == 1:
                theta = angle       # push amplitude toward |1>
            else:
                theta = -angle      # push amplitude toward |0>
            if theta != 0.0:
                self.Q[register, j] = self._R(theta) @ self.Q[register, j]
                # renormalize to guard numerical drift
                nrm = np.linalg.norm(self.Q[register, j])
                if nrm > 0:
                    self.Q[register, j] = self.Q[register, j] / nrm

    # ------------------------------------------------------------------\
    #   OBJECTIVE PLUMBING (identical contract to pso_basic)
    # ------------------------------------------------------------------\
    def surrogate_training_data(self):
        # each register's best location, with the fitness found AT that location.
        # (self.M has already moved on, so it does not match self.F_Pb.)
        evaluated = np.linalg.norm(self.F_Pb, axis=1) < sys.maxsize
        if not np.any(evaluated):
            return None
        return self.Pb[evaluated], self.F_Pb[evaluated]

    def minimize_surrogate_model(self):
        # Fits the surrogate model to the locations that have been evaluated, and minimizes
        # it with the internal optimizer.
        # The result is a PREDICTION, so it is not compared with the evaluated results
        # here. It is handed to queue_proposal(), and it is evaluated with the real
        # objective function before it can count as a result.
        canUseSurrogate = False
        if self.parent == None:
            self.debug_message_printout("ERROR: no parent selected. cannot use surrogate model. continuing with optimization")
            return canUseSurrogate

        if self.surrogateOptimizer == None:
            self.debug_message_printout("ERROR: no second optimizer selected. cannot use surrogate model. continuing with optimization")
            return canUseSurrogate

        # training data: evaluated locations with the fitness found AT those locations
        data = self.surrogate_training_data()
        if data is None:
            return canUseSurrogate
        x_train, y_train = data
        # repeated locations can make the model matrix singular
        x_train, idx = np.unique(x_train, axis=0, return_index=True)
        y_train = y_train[idx]

        try:

            # call up to the parent function to define and fit the surrogate func,
            # and set up the surrogate optimizer
            surrogateOptimizer = self.parent.fit_and_create_surogate(x_train, y_train, self.surrogateOptimizer)

            while not surrogateOptimizer.complete():
                # step through optimizer processing
                surrogateOptimizer.step(suppress_output=True)
                # evaluates the surrogate model, not the real objective function
                surrogateOptimizer.call_objective(allow_update=True)

            proposal = np.array(surrogateOptimizer.get_optimized_soln(), dtype=float).reshape(-1)
            proposal = np.clip(np.round(proposal, self.number_decimals), np.ravel(self.lbound), np.ravel(self.ubound))

            # only evaluate a proposal that is new, and that meets the constraints
            repeated = np.any(np.all(np.abs(x_train - proposal) < 0.5*10.0**(-self.number_decimals), axis=1))
            if (not repeated) and self.constr_func(proposal):
                self.queue_proposal(proposal)

            canUseSurrogate = True

        except Exception as e:
            print(e)
            self.debug_message_printout("ERROR: failed to set up and minimize surrogate model")

        return canUseSurrogate

    def queue_proposal(self, proposal):
        # the next call_objective() evaluates this location with the real objective function
        self.proposal = proposal

    def accept_proposal(self, proposal, proposalFlist):
        # only an evaluated proposal can become the global best. the registers then
        # rotate toward it, like toward any other global best
        if np.linalg.norm(proposalFlist) < np.linalg.norm(self.F_Gb):
            self.F_Gb = np.array([proposalFlist])
            self.Gb = proposal

    def evaluate_proposal(self, allow_update):
        # Evaluates the location proposed by the surrogate model with the real objective
        # function. allow_update stays 0 afterwards, so step() waits for the evaluation of
        # the current register, which has not happened yet.
        self.allow_update = 0
        newFVals, noError = self.obj_func(self.proposal, self.output_size)
        if allow_update:
            self.iter = self.iter + 1 # every objective function call is counted
            if noError == True:
                self.Fvals = np.array(newFVals).reshape(-1, 1)
                proposalFlist = self.objective_function_evaluation(self.Fvals, self.targets)
                self.accept_proposal(1*self.proposal, proposalFlist)
            self.proposal = None
            if not self.Active[self.current_register]:
                # an agent that left through the invisible boundary is never evaluated,
                # so there is nothing to wait for. without this the run would hang
                self.allow_update = 1
        return noError

    def call_objective(self, allow_update):
        if self.proposal is not None:
            return self.evaluate_proposal(allow_update)

        if self.Active[self.current_register]:
            # call the objective function. If there's an issue with the function execution, 'noError' returns False
            newFVals, noError = self.obj_func(self.M[self.current_register], self.output_size)
            if noError == True:
                self.Fvals = np.array(newFVals).reshape(-1, 1)
                if allow_update:
                    # EVALUATE OBJECTIVE FUNCTION - TARGET OR THRESHOLD
                    self.Flist = self.objective_function_evaluation(self.Fvals, self.targets)
                    self.iter = self.iter + 1
                    self.allow_update = 1
                    # record the result now, so that the last evaluation is never lost
                    self.check_global_local(self.Flist, self.current_register)
                else:
                    self.allow_update = 0
            else:
                self.failed_evaluation(allow_update)
            return noError# return is for error reporting purposes only

    def failed_evaluation(self, allow_update):
        # The objective function (e.g., a simulation) reported an error, so there is no
        # fitness for this location.
        # * step() must not run on the values left over from the previous evaluation
        # * the attempt counts as an iteration, because the simulation was called. This
        #   also means that a run where everything fails still ends at maxit
        # * the register is moved to a new location, which the next call evaluates
        # If allow_update is False nothing changes, so the controller can retry the
        # same location.
        self.allow_update = 0
        if allow_update:
            self.iter = self.iter + 1
            point = self.random_feasible_point()
            if point is not None:
                self.M[self.current_register] = point

    def objective_function_evaluation(self, Fvals, targets):
        #pass in the Fvals & targets so that it's easier to track bugs

        # this uses the fitness values and target (or threshold) to determine the Flist values
        # Option #1: TARGET
        # get DISTANCE FROM TARGET
        # Option #2: THRESHOLD
        # use THRESHOLD TO DETERMINE INTEREST
        # if threshold is met, the distance is set to a small value (epsilon).

        epsilon = np.finfo(float).eps #smallest system constant

        Flist = np.zeros(len(Fvals))

        if self.evaluate_threshold == True: #THRESHOLD
            ctr = 0
            for i in targets:
                o_thres = int(self.obj_threshold[ctr].item()) #force type as err check (NumPy 2 safe)
                t = targets[ctr].item()
                fv = Fvals[ctr].item()

                if o_thres == 0: #TARGET. default
                    # sets Flist[ctr] as abs distance of  Fvals[ctr] from target
                    Flist[ctr] = abs(t - fv)

                elif o_thres == 1: #LESS THAN OR EQUAL
                    # checks if the Fvals[ctr] is LESS THAN OR EQUAL to target
                    if fv <= t:
                        Flist[ctr] = epsilon
                    else:
                        Flist[ctr] = abs(t - fv)

                elif o_thres == 2: #GREATER THAN OR EQUAL
                    # checks if the Fvals[ctr] is GREATER THAN OR EQUAL to target
                    if fv >= t:
                        Flist[ctr] = epsilon
                    else:
                        Flist[ctr] = abs(t - fv)

                else: #o_thres == 0. #TARGET. default
                    self.debug_message_printout("ERROR: unrecognized threshold value. Evaluating as TARGET")
                    Flist[ctr] = abs(t - fv)

                ctr = ctr + 1

        else: #TARGET as default
            # arrays are already the same dimensions.
            Flist = abs(targets - Fvals)

        return Flist

    # ------------------------------------------------------------------\
    #   BOUNDS (identical contract; note: no velocity to flip/zero)
    # ------------------------------------------------------------------\
    def check_bounds(self, register):
        update = 0
        for i in range(0,(np.shape(self.M)[1])):
            if (self.lbound[i] > self.M[register,i]) \
               or (self.ubound[i] < self.M[register,i]):
                update = i+1
        return update

    def random_feasible_point(self):
        # Draw a new location that is inside the bounds AND meets the constraints.
        # Every dimension gets its own random number. (One number shared by all
        # dimensions only reaches points on the line from lbound to ubound, so a
        # feasible region away from that line could never be found.)
        # Returns None if nothing feasible is found in max_respawn_tries draws.
        variation = self.ubound - self.lbound
        for i in range(0, self.max_respawn_tries):
            point = np.round(self.rng.random(len(self.lbound))*variation + self.lbound, self.number_decimals)
            # rounding can step just outside of a narrow range
            point = np.clip(point, self.lbound, self.ubound)
            if self.constr_func(point):
                return point
        return None

    def random_bound(self, register):
        # If register is out of bounds, or does not meet the constraints, respawn it
        # at a random location that does.
        if (self.check_bounds(register) > 0) or not self.constr_func(self.M[register]):
            point = self.random_feasible_point()
            if point is None:
                # fall back to the best location this register has already evaluated
                if np.linalg.norm(self.F_Pb[register]) < sys.maxsize:
                    point = 1*self.Pb[register]
                else:
                    msg = "ERROR: no location that meets the constraints was found in " + \
                        str(self.max_respawn_tries) + " random tries. Check constr_func and the bounds."
                    self.debug_message_printout(msg)
                    raise RuntimeError(msg)
            self.M[register] = point

    def reflecting_bound(self, register):
        # The register bounces off of the bound: the overshoot is folded back into the
        # search space. There is no velocity in this optimizer to reverse.
        if self.check_bounds(register) > 0:
            # fold the overshoot back from the wall it crossed, in every dimension
            width = self.ubound - self.lbound
            width = np.where(width == 0, 1.0, width)
            offset = np.mod(self.M[register] - self.lbound, 2*width)
            self.M[register] = np.round(self.lbound + np.where(offset > width, 2*width - offset, offset), self.number_decimals)
            self.M[register] = np.clip(self.M[register], self.lbound, self.ubound)
        # respawn if the constraints are not met
        self.random_bound(register)

    def absorbing_bound(self, register):
        # The register stops where its path from the last location (Mlast) meets the
        # bound. There is no velocity in this optimizer to absorb.
        if self.check_bounds(register) > 0:
            move = self.M[register] - self.Mlast
            fraction = 1.0
            for i in range(0, len(move)):
                if self.M[register,i] > self.ubound[i]:
                    fraction = min(fraction, (self.ubound[i] - self.Mlast[i])/move[i])
                elif self.M[register,i] < self.lbound[i]:
                    fraction = min(fraction, (self.lbound[i] - self.Mlast[i])/move[i])
            self.M[register] = np.round(self.Mlast + fraction*move, self.number_decimals)
            self.M[register] = np.clip(self.M[register], self.lbound, self.ubound)
        # respawn if the constraints are not met
        self.random_bound(register)

    def invisible_bound(self, register):
        if (self.check_bounds(register) > 0) or not self.constr_func(self.M[register]):
            self.Active[register] = 0
            if self.all_inactive():
                self.debug_message_printout("WARNING: every register has left the search space (INVISIBLE boundary). Ending the optimization early.")

    def handle_bounds(self, register):
        if self.boundary == 1:
            self.random_bound(register)
        elif self.boundary == 2:
            self.reflecting_bound(register)
        elif self.boundary == 3:
            self.absorbing_bound(register)
        elif self.boundary == 4:
            self.invisible_bound(register)
        else:
            self.debug_message_printout("Error: No boundary is set!")

    def check_global_local(self, Flist, register):
        if np.linalg.norm(Flist) < np.linalg.norm(self.F_Gb):
            self.F_Gb = np.array([Flist])
            self.Gb = np.array(self.M[register])

        if np.linalg.norm(Flist) < np.linalg.norm(self.F_Pb[register]):
            self.F_Pb[register] = np.squeeze(Flist)
            self.Pb[register] = self.M[register]

    def update_point(self, register):
        # Gate-based analog of the classical PSO position+velocity update:
        #   1) rotate this register's qubits toward the current best (search)
        #   2) measure -> collapse -> decode into a new classical position
        self.Mlast = 1*self.M[register]
        self.rotate_toward_best(register)
        bits = self._measure_qubit_bits()[register:register+1]
        self.M[register] = self._decode_and_scale(bits)[0]

    def converged(self):
        convergence = np.linalg.norm(self.F_Gb) < self.E_TOL
        return convergence

    def maxed(self):
        max_iter = self.iter >= self.maxit
        return max_iter

    def all_inactive(self):
        # With the INVISIBLE boundary (4), registers that leave are not evaluated again.
        # Once all of them have left, iter cannot advance, so the run has to end.
        return not np.any(self.Active)

    def complete(self):
        done = self.converged() or self.maxed() or self.all_inactive()
        return done

    def step(self, suppress_output):
        if not suppress_output:
            msg = "\n-----------------------------\n" + \
                "STEP #" + str(self.iter) +"\n" + \
                "-----------------------------\n" + \
                "Current Particle:\n" + \
                str(self.current_register) +"\n" + \
                "Current Particle Location\n" + \
                str(self.M[self.current_register]) +"\n" + \
                "Absolute mean deviation\n" + \
                str(self.absolute_mean_deviation_of_registers()) +"\n" + \
                "-----------------------------"
            self.debug_message_printout(msg)

        if self.allow_update:
            if self.Active[self.current_register]:
                self.update_point(self.current_register)
                self.handle_bounds(self.current_register)
            self.current_register = self.current_register + 1

            if self.current_register == self.number_of_registers:
                if self.useSurrogateModel == True:
                    self.minimize_surrogate_model()
                self.current_register = 0

            if self.complete() and not suppress_output:
                msg = "\nOPTIMIZATION COMPLETE:\nPoints: \n" + str(self.Gb) + "\n" + \
                    "Iterations: \n" + str(self.iter) + "\n" + \
                    "Flist: \n" + str(self.F_Gb) + "\n" + \
                    "Norm Flist: \n" + str(np.linalg.norm(self.F_Gb)) + "\n"
                self.debug_message_printout(msg)

    # ------------------------------------------------------------------\
    #   EXPORT / IMPORT (adds Q + gate params; drops velocity)
    # ------------------------------------------------------------------\
    def export_swarm(self):
        #These do NOT export.
        # self.parent, self.obj_func, self.constr_func -- runtime objects
        # self.number_decimals, self.boundary -- can be changed between runs
        # These export:
        swarm_export = {
            # values that define the register and current solution space
            'evaluate_threshold': [self.evaluate_threshold],
            'obj_threshold': [self.obj_threshold],
            'targets': [self.targets],
            'lbound': [self.lbound],
            'ubound': [self.ubound],
            'output_size': [self.output_size],
            'input_size': [self.input_size],
            # convergence and step criteria
            'maxit': [self.maxit],
            'E_TOL': [self.E_TOL],
            'iter': [self.iter],
            'current_register': [self.current_register],
            'allow_update': [self.allow_update],
            # optimizer specific
            'bits_per_var': [self.bits_per_var],
            'delta_theta': [self.delta_theta],
            'n_qubits': [self.n_qubits],
            'number_of_registers': [self.number_of_registers],
            'Q': [self.Q],
            # shared format vars for AntennaCAT set
            'M': [self.M],
            'Active': [self.Active],
            'Gb': [self.Gb],
            'F_Gb': [self.F_Gb],
            'Pb': [self.Pb],
            'F_Pb': [self.F_Pb],
            'Flist': [self.Flist],
            'Fvals': [self.Fvals],
            'Mlast': [self.Mlast]
            }

        return swarm_export # this is turned into a dataframe in the driver class

    def import_swarm(self, swarm_export):
        # swarm export is a dataframe. this is unpacked and converted just like
        # with the initialized opt_df params

        self.evaluate_threshold = bool(swarm_export['evaluate_threshold'][0])
        self.obj_threshold = np.array(swarm_export['obj_threshold'][0])
        self.targets = np.array(swarm_export['targets'][0]).reshape(-1, 1)

        self.lbound = np.array(swarm_export['lbound'][0])
        self.ubound = np.array(swarm_export['ubound'][0])
        self.output_size = int(swarm_export['output_size'][0])
        self.input_size = int(swarm_export['input_size'][0])
        # convergence and step criteria
        self.maxit = int(swarm_export['maxit'][0])
        self.E_TOL = float(swarm_export['E_TOL'][0])
        self.iter = int(swarm_export['iter'][0])
        self.current_register = int(swarm_export['current_register'][0])
        self.allow_update = int(swarm_export['allow_update'][0])

        # optimizer specific
        self.bits_per_var = int(swarm_export['bits_per_var'][0])
        self.delta_theta = float(swarm_export['delta_theta'][0])
        self.n_qubits = int(swarm_export['n_qubits'][0])
        self.number_of_registers = int(swarm_export['number_of_registers'][0])
        self.Q = np.array(swarm_export['Q'][0])

        # shared format vars for AntennaCAT set
        self.M = np.array(swarm_export['M'][0])
        self.Active = np.array(swarm_export['Active'][0])
        self.Gb = np.array(swarm_export['Gb'][0])
        self.F_Gb = np.array(swarm_export['F_Gb'][0])
        self.Pb = np.array(swarm_export['Pb'][0])
        self.F_Pb = np.array(swarm_export['F_Pb'][0])
        self.Flist = np.array(swarm_export['Flist'][0])
        self.Fvals = np.array(swarm_export['Fvals'][0])
        self.Mlast = np.array(swarm_export['Mlast'][0])

        # rebuild runtime-only helpers (not exported)
        self.H = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])
        self._decode_w = (2.0 ** np.arange(self.bits_per_var - 1, -1, -1))
        self._decode_norm = (2.0 ** self.bits_per_var) - 1.0

    # ------------------------------------------------------------------\
    #   GETTERS (identical contract)
    # ------------------------------------------------------------------\
    def get_obj_inputs(self):
        if self.proposal is not None:
            return np.vstack(self.proposal)
        return np.vstack(self.M[self.current_register])

    def get_convergence_data(self):
        best_eval = np.linalg.norm(self.F_Gb)
        iteration = 1*self.iter
        return iteration, best_eval

    def get_optimized_soln(self):
        return self.Gb.reshape(-1, 1) #standardization

    def get_optimized_outs(self):
        return self.F_Gb[0] #correction for extra brackets that happen with the math/passing

    def absolute_mean_deviation_of_registers(self):
        mean_data = np.array(np.mean(self.M, axis=0)).reshape(1, -1)
        abs_data = np.zeros(np.shape(self.M))
        for i in range(0,self.number_of_registers):
            abs_data[i] = np.squeeze(np.abs(self.M[i]-mean_data))

        abs_mean_dev = np.linalg.norm(np.mean(abs_data,axis=0))
        return abs_mean_dev

    def debug_message_printout(self, msg):
        if self.parent == None:
            print(msg)
        else:
            self.parent.debug_message_printout(msg)
