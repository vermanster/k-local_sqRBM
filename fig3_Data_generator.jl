""" Generates the Continuously Tunable Target Family (CTTF), defined in Sec. IV A and Fig. 3.

For each system size n and measurement rate p, an n-qubit chain starts in |0…0⟩ and
evolves through L = 10n layers. Each layer is a brickwork of haar random two-qubit
unitaries (open boundaries) followed by a projective Z measurement of each qubit
with probability p, including after the final layer.

Outputs (run from the repository root):
  Dataset/Probs_{n}/p_{p}/state_probs_{s}.csv   target distribution |<v|psi>|^2, one sample per file
  Dataset/Probs_{n}/ent_total.csv               mean half-chain entanglement entropy (bits), one row per p

Basis ordering follows Yao (little-endian): row v+1 holds P(v), with qubit 1 as the least significant bit of v.

"""
using Yao
using LinearAlgebra
using Statistics
using Random
using DelimitedFiles
using Printf

#6-12 required for the min_m graph in fig5
const N_LIST     = 6:12                     # number of qubits (= visible units)
const P_LIST     = range(0.0, 1.0; length=101)
const N_SAMPLES  = 200                      # independent circuit realisations per (n, p)

const DEPTH_MULT = 10                       # circuit depth L = DEPTH_MULT * n
const BASE_SEED  = 42


# For a Haar-random d X d unitary (Ref: Mezzadri, Notices AMS 54, 592 (2007)).
# The Q factor of the QR decomposition of a complex Gaussian matrix is Haar-distributed
# only after each column is multiplied by the phase of the matching diagonal entry of R.
# Yao's rand_unitary returns Q without this correction, which biases the distribution.

function haar_unitary(d::Int)
    Z = randn(ComplexF64, d, d)             # complex Gaussian matrix (corresponds to Ginibre)
    F = qr(Z)
    phases = sign.(diag(F.R))               # sign(z) = z/|z| for complex z
    return Matrix(F.Q) * Diagonal(phases)
end

#Original one, without Haar random ensured:

# function brickwork_layer!(state, n)
#     for i in 1:2:n-1                        # even bonds
#         apply!(state, put(n, (i, i+1) => matblock(rand_unitary(4))))
#     end
#     for i in 2:2:n-1                        # odd bonds
#         apply!(state, put(n, (i, i+1) => matblock(rand_unitary(4))))
#     end
# end

function brickwork_layer!(state, n)
    for i in 1:2:n-1                        # even bonds
        apply!(state, put(n, (i, i+1) => matblock(haar_unitary(4))))
    end
    for i in 2:2:n-1                        # odd bonds 
        apply!(state, put(n, (i, i+1) => matblock(haar_unitary(4))))
    end
end

# collapses the state onto the outcome
function measure_layer!(state, n, p)
    for q in 1:n
        rand() < p && measure!(state, q)    
    end
end

#Circuit Function: 
function monitored_circuit(n, p, depth)
    state = zero_state(n)
    for _ in 1:depth
        brickwork_layer!(state, n)
        measure_layer!(state, n, p)
    end
    return state
end

# Von Neumann entropy (base 2) of the reduced state on the first half of the chain.
function half_chain_entropy(state, n)
    ρA = density_matrix(state, 1:n÷2)
    λ = eigvals(Hermitian(Matrix(ρA)))
    λ = λ[λ .> 1e-12]                       # In order to get a result. 
    return -sum(λ .* log2.(λ))
end

for n in N_LIST
    depth = DEPTH_MULT * n
    ent_path = @sprintf("Dataset/Probs_%d/ent_total.csv", n)
    ent_total = Float64[]

    for (ip, p) in enumerate(P_LIST)
        
        # Seed per (n, p) so any single point can be regenerated independently.
        Random.seed!(BASE_SEED + 1000n + ip)

        dir = @sprintf("Dataset/Probs_%d/p_%.3f", n, p)
        mkpath(dir)
        ent_samples = Float64[]

        for s in 1:N_SAMPLES
            state = monitored_circuit(n, p, depth)

            probs = abs2.(statevec(state))
            probs ./= sum(probs)
            writedlm(joinpath(dir, "state_probs_$(s).csv"), probs, ',')

            push!(ent_samples, half_chain_entropy(state, n))
        end

        push!(ent_total, mean(ent_samples))
        writedlm(ent_path, ent_total, ',')   # rewritten each p as a checkpoint
        @printf("n = %d, p = %.3f, mean entropy = %.4f\n", n, p, mean(ent_samples))
    end
end