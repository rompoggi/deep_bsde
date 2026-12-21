from solver import DeepBSDE
import torch
import math

if __name__ == "__main__":
    d = 100
    T = 3/10
    N = 20
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    xi = torch.zeros(d, dtype=torch.float64)
    
    f = lambda t, x, y ,z: y-y**3
    
    # the solver from the paper solves partial_t u + 1/2 delta_x u + f(u, grad_x u) = 0
    # the example below solves partial_t + delta_x u + u - u^3 = 0
    # Hence we have v(t,x) = u(t, sqrt(2) x), so we have to adapt g and xi a little.
    g_original = lambda x: 1/(2 + 2/5 * torch.sum(x**2, dim=1))
    g = lambda x: g_original(math.sqrt(2) * x)
    
    lr = 5e-4
    
    solver = DeepBSDE(N, f, g, xi / math.sqrt(2), T, d).to(device) # dividing xi = 0 by sqrt(2) for completeness, but is unecessary
    
    torch.nn.init.uniform_(solver.u, 0.3, 0.6)
    torch.init.uniform_(solver.z0, -0.1, 0.1)
    
    lr = 5e-4
    
    U = solver.train(lr, batch_size=64, steps=40_000, log_every=100)
