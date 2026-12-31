#! /usr/bin/python3

##--------------------------------------------------------------------\
#   surrogate_model_optimization
#   './surrogate_model_optimization/src/optimizers/surrogate_de.py'
#   Differential Evolution (DE) class. Storn & Price (1997). An
#       evolutionary algorithm modified for the AntennaCAT optimizer set. 
# 
#       Where the basic GA example breeds offspring by crossover + random mutation, 
#       DE builds each trial vector from the scaled DIFFERENCE of randomly
#       chosen population members, so the mutation step size self-adapts
#       to the population's spread in each dimension.
#
#       Follows the AntennaCAT pso_basic / genetic_python template:
#       decoupled step()/call_objective(), one objective evaluation per
#       controller loop pass. Synchronous (classic) DE: all trial
#       vectors for a generation are staged from the current population
#       when the individual counter wraps; each loop pass evaluates one
#       trial; step() consumes the result with greedy parent-vs-trial
#       selection.
#
#       Strategies (STRATEGY in opt_df):
#         1 = DE/rand/1/bin            (classic, most robust)
#         2 = DE/best/1/bin            (greedier, faster on unimodal)
#         3 = DE/current-to-best/1/bin (compromise)
#
#   Author(s): Lauren Linkous, (template: Jonathan Lundquist)
#   Last update: June 11, 2026
##--------------------------------------------------------------------\

import numpy as np
from numpy.random import Generator, MT19937
import sys
# overflow, divide-by-zero and invalid values are raised so that they can be caught.
# underflow only rounds a tiny number to 0, so it is not treated as an error
np.seterr(all='raise', under='ignore')


class de:
    # arguments should take the form:
    # de([[float, float, ...]], [[float, float, ...]], [[float, ...]], float, int,
    # func, func,
    # dataFrame,
    # class obj,
    # bool, [int, int, ...],
    # int)
    #
    # opt_df contains class-specific tuning parameters
    # POPULATION_SIZE: int. number of vectors NP. typical: 5*n to 10*n,
    #                  minimum 4 (the mutation draws 3 distinct others).
    # MUTATION_F: float. differential weight F in (0, 2]. typical 0.5-0.8
    # CROSS_RATE: float. crossover probability CR in [0, 1]. typical 0.7-0.9
    #                  (name matches genetic_python's CROSS_RATE)
    # STRATEGY: int. 1 = rand/1/bin, 2 = best/1/bin, 3 = current-to-best/1/bin
    # BOUNDARY: int. 1 = random, 2 = reflecting, 3 = absorbing
    #                  (per-component repair, matching the swarm set's options)
    #

    def __init__(self, lbound, ubound, targets, E_TOL, maxit,
                 obj_func, constr_func,
                 opt_df,
                 parent=None,
                 evaluate_threshold=False, obj_threshold=None,
                 useSurrogateModel=False, surrogateOptimizer=None,
                 decimal_limit=4):

        # Optional parent class func call to write out values that trigger constraint issues
        self.parent = parent
        # vars for using surrogate model
        self.useSurrogateModel = useSurrogateModel # bool for if using surrogate model
        self.surrogateOptimizer = surrogateOptimizer     # pass in the class for the surrogate model
                                                   # optimizer. this is configured as needed
        self.proposal = None      # location proposed by the surrogate model, waiting to be evaluated

        self.number_decimals = int(decimal_limit)  # limit the number of decimals
                                              # used in cases where real life has limitations on resolution

        # evaluation method for targets
        # True: Evaluate as true targets
        # False: Evaluate as thresholds based on information in obj_threshold
        if evaluate_threshold == False:
            self.evaluate_threshold = False
            self.obj_threshold = None
        else:
            if not(len(obj_threshold) == len(targets)):
                self.debug_message_printout("WARNING: THRESHOLD option selected. +\
                Dimensions for THRESHOLD do not match TARGET array. Defaulting to TARGET search.")
                self.evaluate_threshold = False
                self.obj_threshold = None
            else:
                self.evaluate_threshold = evaluate_threshold  # bool
                self.obj_threshold = np.array(obj_threshold).reshape(-1, 1)  # np.array

        # unpack the opt_df standardized vals
        NO_OF_VECTORS = int(opt_df['POPULATION_SIZE'][0])
        self.mutation_F = float(opt_df['MUTATION_F'][0])
        self.cross_rate = float(opt_df['CROSS_RATE'][0])
        self.strategy = int(opt_df['STRATEGY'][0])
        self.boundary = int(opt_df['BOUNDARY'][0])

        if NO_OF_VECTORS < 4:
            self.debug_message_printout("WARNING: DE requires a population of at \
                least 4 (mutation draws 3 distinct other vectors). Setting to 4.")
            NO_OF_VECTORS = 4

        # optimizer init:
        heightl = np.shape(lbound)[0]
        widthl = np.shape(lbound)[1]
        heightu = np.shape(ubound)[0]
        widthu = np.shape(ubound)[1]

        lbound = np.array(lbound[0], dtype=float)
        ubound = np.array(ubound[0], dtype=float)

        self.rng = Generator(MT19937())

        if ((heightl > 1) and (widthl > 1)) \
           or ((heightu > 1) and (widthu > 1)) \
           or (heightu != heightl) \
           or (widthl != widthu):

            if self.parent == None:
                pass
            else:
                self.parent.debug_message_printout("Error lbound and ubound must be 1xN-dimensional \
                                                        arrays with the same length")

        else:

            self.lbound = lbound
            self.ubound = ubound
            self.n = int(len(lbound))

            '''
            self.M                  : (NP, n) current population (the parents).
            self.F_pop              : (NP,)  scalar fitness per parent (norm of Flist).
            self.F_pop_list         : (NP, out) Flist per parent.
            self.Trials             : (NP, n) staged trial vectors for this generation.
            self.output_size        : An integer value for the output size of obj func.
            self.Gb                 : Global best position.
            self.F_Gb               : Fitness value corresponding to the global best position.
            self.targets            : Target values for the optimization process.
            self.maxit              : Maximum number of OBJECTIVE CALLS.
            self.E_TOL              : Error tolerance.
            self.obj_func           : Objective function to be optimized.
            self.constr_func        : Constraint function.
            self.iter               : Objective function call count.
            self.current_individual : Index of the trial being evaluated this pass.
            self.generation         : Completed generation count.
            self.init_generation    : True while evaluating the initial population.
            self.allow_update       : Flag indicating whether to allow updates.
            self.Flist              : Fitness (distance) of the most recent evaluation.
            self.Fvals              : Raw objective outputs of the most recent evaluation.
            '''

            self.output_size = len(targets)
            self.targets = np.array(targets).reshape(-1, 1)
            self.maxit = maxit
            self.E_TOL = E_TOL
            self.obj_func = obj_func
            self.constr_func = constr_func
            self.iter = 0
            self.allow_update = 0
            self.Flist = []
            self.Fvals = []
            self.number_of_vectors = NO_OF_VECTORS
            self.current_individual = 0
            self.generation = 0
            self.init_generation = True

            # initial population: random feasible points (respawn on
            # constraint violation, like the swarm template)
            self.max_respawn_tries = 10000 # limit for the random search for a feasible location
            self.M = np.zeros((NO_OF_VECTORS, self.n))
            for i in range(NO_OF_VECTORS):
                self.M[i] = self.random_feasible_point()

            self.F_pop = sys.maxsize * np.ones(NO_OF_VECTORS)
            self.F_pop_list = sys.maxsize * np.ones((NO_OF_VECTORS, self.output_size))

            # generation 0 'trials' are the parents themselves: the first
            # NP loop passes evaluate the initial population.
            self.Trials = self.M.copy()

            # global best
            self.Gb = sys.maxsize * np.ones(self.n)
            self.F_Gb = sys.maxsize * np.ones((1, self.output_size))

            self.debug_message_printout("DE successfully initialized")

    def debug_message_printout(self, msg):
        if self.parent == None:
            pass
        else:
            self.parent.debug_message_printout(msg)

    def objective_function_evaluation(self, Fvals, targets):
        # pass in the Fvals & targets so that it's easier to track bugs
        # identical to the pso_basic implementation.
        epsilon = np.finfo(float).eps

        Flist = np.zeros(len(Fvals))

        if self.evaluate_threshold == True:  # THRESHOLD
            ctr = 0
            for i in targets:
                o_thres = int(self.obj_threshold[ctr].item())
                t = targets[ctr].item()
                fv = Fvals[ctr].item()

                if o_thres == 0:  # TARGET. default
                    Flist[ctr] = abs(t - fv)
                elif o_thres == 1:  # LESS THAN OR EQUAL
                    if fv <= t:
                        Flist[ctr] = epsilon
                    else:
                        Flist[ctr] = abs(t - fv)
                elif o_thres == 2:  # GREATER THAN OR EQUAL
                    if fv >= t:
                        Flist[ctr] = epsilon
                    else:
                        Flist[ctr] = abs(t - fv)
                else:
                    self.debug_message_printout("ERROR: unrecognized threshold value. Evaluating as TARGET")
                    Flist[ctr] = abs(t - fv)
                ctr = ctr + 1
        else:  # TARGET as default
            Flist = abs(targets - Fvals)

        return Flist

    def surrogate_training_data(self):
        # the population, with the fitness found AT those vectors
        evaluated = self.F_pop < sys.maxsize
        if not np.any(evaluated):
            return None
        return self.M[evaluated], self.F_pop_list[evaluated]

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
        # only an evaluated proposal can become the global best
        flist = np.atleast_1d(np.squeeze(np.asarray(proposalFlist)))
        if np.linalg.norm(flist) < np.linalg.norm(self.F_Gb):
            self.F_Gb = np.array([flist])
            self.Gb = 1*proposal
        # it also joins the population, in place of the worst vector, if it is better.
        # this is how the proposal reaches the next generation
        worst = int(np.argmax(self.F_pop))
        if np.linalg.norm(flist) < self.F_pop[worst]:
            self.M[worst] = proposal
            self.F_pop[worst] = np.linalg.norm(flist)
            self.F_pop_list[worst] = flist

    def evaluate_proposal(self, allow_update):
        # Evaluates the location proposed by the surrogate model with the real objective
        # function. allow_update stays 0 afterwards, so step() waits for the evaluation of
        # the current trial vector, which has not happened yet.
        self.allow_update = 0
        newFVals, noError = self.obj_func(self.proposal, self.output_size)
        if allow_update:
            self.iter = self.iter + 1 # every objective function call is counted
            if noError == True:
                self.Fvals = np.array(newFVals).reshape(-1, 1)
                proposalFlist = self.objective_function_evaluation(self.Fvals, self.targets)
                self.accept_proposal(1*self.proposal, proposalFlist)
            self.proposal = None
        return noError

    def call_objective(self, allow_update):
        if self.proposal is not None:
            return self.evaluate_proposal(allow_update)

        # evaluates the objective function at the current TRIAL vector AND
        # computes the target/threshold fitness. After this returns,
        # get_latest_eval() and converged() reflect the evaluation that
        # just happened, BEFORE the next step() consumes it (selection)
        # and advances.
        newFVals, noError = self.obj_func(self.Trials[self.current_individual],
                                          self.output_size)
        if noError == True:
            self.Fvals = np.array(newFVals).reshape(-1, 1)
            if allow_update:
                # EVALUATE OBJECTIVE FUNCTION - TARGET OR THRESHOLD
                self.Flist = self.objective_function_evaluation(self.Fvals, self.targets)
                self.iter = self.iter + 1
                self.allow_update = 1
                # record the result now, so that the last evaluation is never lost
                if np.linalg.norm(self.Flist) < np.linalg.norm(self.F_Gb):
                    self.F_Gb = np.array([np.atleast_1d(np.squeeze(np.asarray(self.Flist)))])
                    self.Gb = 1 * self.Trials[self.current_individual]
            else:
                self.allow_update = 0
        elif allow_update:
            # failed evaluation. this trial gets the worst fitness (never the fitness of
            # the previous trial), so its parent survives. the attempt counts as an
            # iteration, and step() moves on to the next individual.
            self.Flist = sys.maxsize * np.ones((self.output_size, 1))
            self.iter = self.iter + 1
            self.allow_update = 1
        else:
            # paused. nothing changes, so the controller can retry the same trial
            self.allow_update = 0
        return noError  # return is for error reporting purposes only

    def step(self, suppress_output):
        if not suppress_output:
            msg = "\n-----------------------------\n" + \
                "STEP #" + str(self.iter) + "\n" + \
                "-----------------------------\n" + \
                "Generation:\n" + \
                str(self.generation) + "\n" + \
                "Current Individual:\n" + \
                str(self.current_individual) + "\n" + \
                "Current Trial Vector:\n" + \
                str(self.Trials[self.current_individual]) + "\n" + \
                "Parent Fitness (norm):\n" + \
                str(self.F_pop[self.current_individual]) + "\n" + \
                "-----------------------------"
            self.debug_message_printout(msg)

        if self.allow_update:
            # 1. CONSUME the previously evaluated trial (fresh data from
            #    the last call_objective): greedy selection. the trial
            #    replaces its parent if it is at least as good. <= (not <)
            #    is the standard DE choice - it lets the population drift
            #    across plateaus.
            i = self.current_individual
            trial_norm = np.linalg.norm(self.Flist)
            if trial_norm <= self.F_pop[i]:
                self.M[i] = self.Trials[i]
                self.F_pop[i] = trial_norm
                self.F_pop_list[i] = np.squeeze(np.asarray(self.Flist))
                # (the global best was already updated in call_objective)

            # 2. ADVANCE to the next individual. when the counter wraps,
            #    the generation is complete: stage a full set of new trial
            #    vectors from the (just-updated) population.
            self.current_individual = self.current_individual + 1
            if self.current_individual == self.number_of_vectors:
                self.current_individual = 0
                self.generation = self.generation + 1
                self.init_generation = False
                self.stage_trials()
                if self.useSurrogateModel == True:
                    self.minimize_surrogate_model()

            if self.complete() and not suppress_output:
                msg = "\nOPTIMIZATION COMPLETE:\nPoints: \n" + str(self.Gb) + "\n" + \
                    "Iterations: \n" + str(self.iter) + "\n" + \
                    "Generations: \n" + str(self.generation) + "\n" + \
                    "Flist: \n" + str(self.F_Gb) + "\n" + \
                    "Norm Flist: \n" + str(np.linalg.norm(self.F_Gb)) + "\n"
                self.debug_message_printout(msg)

    def stage_trials(self):
        # build one trial vector per parent via differential mutation +
        # binomial crossover. SYNCHRONOUS DE: every mutant is built from
        # the population as it stands at the start of the generation.
        best = int(np.argmin(self.F_pop))
        for i in range(self.number_of_vectors):
            tries = 0
            while tries < 100:
                tries = tries + 1
                trial = self.make_trial(i, best)
                if self.constr_func(trial):
                    break
            else:
                # constraint never satisfied: random feasible respawn,
                # like the swarm template
                trial = self.random_feasible_point()
            self.Trials[i] = trial

    def random_feasible_point(self):
        # random location that is inside the bounds and meets the constraints
        variation = self.ubound - self.lbound
        for k in range(self.max_respawn_tries):
            x = np.round(self.rng.random(self.n) * variation + self.lbound, self.number_decimals)
            x = np.clip(x, self.lbound, self.ubound) # rounding can step outside of a narrow range
            if self.constr_func(x):
                return x
        msg = "ERROR: no location that meets the constraints was found in " + \
            str(self.max_respawn_tries) + " random tries. Check constr_func and the bounds."
        self.debug_message_printout(msg)
        raise RuntimeError(msg)

    def make_trial(self, i, best):
        # choose 3 distinct population members, all different from i
        choices = [k for k in range(self.number_of_vectors) if k != i]
        r1, r2, r3 = self.rng.choice(choices, size=3, replace=False)

        # differential mutation
        if self.strategy == 2:    # DE/best/1
            mutant = self.M[best] + self.mutation_F * (self.M[r1] - self.M[r2])
        elif self.strategy == 3:  # DE/current-to-best/1
            mutant = self.M[i] \
                + self.mutation_F * (self.M[best] - self.M[i]) \
                + self.mutation_F * (self.M[r1] - self.M[r2])
        else:                     # DE/rand/1 (default)
            mutant = self.M[r1] + self.mutation_F * (self.M[r2] - self.M[r3])

        # binomial crossover. jrand guarantees the trial inherits at
        # least one mutant component (otherwise trial == parent).
        trial = self.M[i].copy()
        jrand = int(self.rng.integers(0, self.n))
        for j in range(self.n):
            if (self.rng.random() < self.cross_rate) or (j == jrand):
                trial[j] = mutant[j]

        # per-component bounds repair, matching the swarm set's options
        for j in range(self.n):
            if (trial[j] < self.lbound[j]) or (trial[j] > self.ubound[j]):
                if self.boundary == 2:    # reflecting
                    if trial[j] < self.lbound[j]:
                        trial[j] = self.lbound[j] + (self.lbound[j] - trial[j])
                    else:
                        trial[j] = self.ubound[j] - (trial[j] - self.ubound[j])
                    # reflection can overshoot on large violations
                    trial[j] = min(max(trial[j], self.lbound[j]), self.ubound[j])
                elif self.boundary == 3:  # absorbing (clamp)
                    trial[j] = min(max(trial[j], self.lbound[j]), self.ubound[j])
                else:                     # random (default)
                    trial[j] = self.lbound[j] + self.rng.random() \
                        * (self.ubound[j] - self.lbound[j])

        # rounding can step outside of a narrow range
        return np.clip(np.round(trial, self.number_decimals), self.lbound, self.ubound)

    # funcs from other optimizers in the AntennaCAT set for stop conditions

    def get_latest_eval(self):
        # L2 norm of the fitness of the MOST RECENTLY evaluated trial
        # (pending, not yet consumed by step()'s selection).
        if self.allow_update and np.shape(self.Flist)[0] > 0:
            return np.linalg.norm(self.Flist)
        return None

    def converged(self):
        convergence = np.linalg.norm(self.F_Gb) < self.E_TOL
        return convergence

    def maxed(self):
        max_iter = self.iter >= self.maxit
        return max_iter

    def complete(self):
        done = self.converged() or self.maxed()
        return done

    def get_convergence_data(self):
        best_eval = np.linalg.norm(self.F_Gb)
        return self.iter, best_eval

    def get_optimized_soln(self):
        return np.vstack(self.Gb)

    def get_optimized_outs(self):
        return np.vstack(np.atleast_1d(np.squeeze(self.F_Gb)))

    # for plotting
    def get_search_locations(self):
        return self.M

    def get_fitness_values(self):
        return self.F_pop_list

    def absolute_mean_deviation_of_population(self):
        # population spread metric, analogous to the PSO version. useful
        # as a stagnation diagnostic: DE's step sizes scale with this.
        abs_mean_dev = np.mean(np.abs(self.M - np.mean(self.M, axis=0)), axis=0)
        return np.linalg.norm(abs_mean_dev)

    def export_de(self):
        de_export = {
            'evaluate_threshold': [self.evaluate_threshold],
            'obj_threshold': [self.obj_threshold],
            'targets': [self.targets],
            'lbound': [self.lbound],
            'ubound': [self.ubound],
            'output_size': [self.output_size],
            'maxit': [self.maxit],
            'E_TOL': [self.E_TOL],
            'mutation_F': [self.mutation_F],
            'cross_rate': [self.cross_rate],
            'strategy': [self.strategy],
            'boundary': [self.boundary],
            'number_of_vectors': [self.number_of_vectors],
            'iter': [self.iter],
            'generation': [self.generation],
            'init_generation': [self.init_generation],
            'current_individual': [self.current_individual],
            'allow_update': [self.allow_update],
            'M': [self.M],
            'F_pop': [self.F_pop],
            'F_pop_list': [self.F_pop_list],
            'Trials': [self.Trials],
            'Gb': [self.Gb],
            'F_Gb': [self.F_Gb],
            'Flist': [self.Flist],
            'Fvals': [self.Fvals]}
        return de_export

    def import_de(self, de_export, obj_func):
        self.evaluate_threshold = de_export['evaluate_threshold'][0]
        self.obj_threshold = de_export['obj_threshold'][0]
        self.targets = de_export['targets'][0]
        self.lbound = de_export['lbound'][0]
        self.ubound = de_export['ubound'][0]
        self.output_size = de_export['output_size'][0]
        self.maxit = de_export['maxit'][0]
        self.E_TOL = de_export['E_TOL'][0]
        self.mutation_F = de_export['mutation_F'][0]
        self.cross_rate = de_export['cross_rate'][0]
        self.strategy = de_export['strategy'][0]
        self.boundary = de_export['boundary'][0]
        self.number_of_vectors = de_export['number_of_vectors'][0]
        self.iter = de_export['iter'][0]
        self.generation = de_export['generation'][0]
        self.init_generation = de_export['init_generation'][0]
        self.current_individual = de_export['current_individual'][0]
        self.allow_update = de_export['allow_update'][0]
        self.M = de_export['M'][0]
        self.F_pop = de_export['F_pop'][0]
        self.F_pop_list = de_export['F_pop_list'][0]
        self.Trials = de_export['Trials'][0]
        self.Gb = de_export['Gb'][0]
        self.F_Gb = de_export['F_Gb'][0]
        self.Flist = de_export['Flist'][0]
        self.Fvals = de_export['Fvals'][0]
        self.n = int(len(self.lbound))
        self.obj_func = obj_func
