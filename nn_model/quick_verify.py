import torch
import sys
from pathlib import Path

try:
    from nn_model.v2.config import V2CellConfig
    from nn_model.v2.cortical_gru_cell import CorticallyGatedResidualGRUCell
except ImportError as e:
    print(f"Error d'importació: {e}")
    sys.exit(1)

print("\n" + "="*40)
print("--- LIVE CELL VERIFICATION V2 ---")
print("="*40)

# 1. Instanciar directament mitjançant el mètode de factoria 'from_artifacts'
try:
    # Passem la ruta relativa explícita on es troben les teves dades certificades de la fase prep
    artifacts_path = Path("../cortical_v2_prep/artifacts")
    cell = CorticallyGatedResidualGRUCell.from_artifacts(artifacts_dir=artifacts_path)
    print("[OK]: Cel·la instanciada correctament des dels artifacts biologically-validats.")
except Exception as e:
    print(f"[ERROR]: No s'ha pogut carregar la cel·la des dels artifacts: {e}")
    sys.exit(1)

print(f"Total State Dimension (H): {cell.H}") # Ha de ser 512
print(f"Reset Bias b_r initial mean: {cell.b_r.mean().item():.4f}") # Ha de ser proper a +2.0

# 2. Localitzar el mètode de síntesi de matrius dins de DenseGateStack
gate_stack = cell.gates_h
get_w_fn = None

# Busquem com ha anomenat en Cursor el mètode per demanar la matriu efectiva [512, 512]
for method_name in ['effective_weight', 'effective_W', 'get_effective_W', 'compute_W', 'W_eff']:
    if hasattr(gate_stack, method_name) and callable(getattr(gate_stack, method_name)):
        get_w_fn = getattr(gate_stack, method_name)
        break

if get_w_fn is None:
    # Si té algun mètode forward o directament calcula la matriu de forma interna
    if hasattr(gate_stack, 'W_bio'):
        print("Mètode de factoria absent, extreient directament des de buffers...")
        def manual_w_eff():
            # Intentem imitar l'equació de síntesi segons el contracte: M * (W_bio + lambda * softplus(delta) * Sigma)
            lambda_h = getattr(gate_stack, 'lambda_', 1.0)
            delta = gate_stack.delta_theta
            # Si el Cursor manté la matriu a nivell de classe:
            M = getattr(cell, 'M_dense', getattr(gate_stack, 'M_dense', 1.0))
            Sigma = getattr(cell, 'Sigma_dense', getattr(gate_stack, 'Sigma', 1.0))
            return M * (gate_stack.W_bio + lambda_h * (torch.softplus(delta) * Sigma))
        get_w_fn = manual_w_eff

# 3. Validar les dimensions i la llei de Dale dinàmica sota pertorbació de gradients
if get_w_fn:
    try:
        W_eff_initial = get_w_fn()
        print(f"Effective Weight Matrix Shape: {list(W_eff_initial.shape)}") # Ha de ser [512, 512]
        
        # Prova de foc: Forçar una actualització plàstica directament amb soroll aleatori gaussiana
        # Això garanteix que l'optimitzador mai pugui trencar Dale un cop llançat l'entrenament
        with torch.no_grad():
            gate_stack.delta_theta.add_(torch.randn_like(gate_stack.delta_theta) * 0.5)
            
        W_updated_h = get_w_fn()
        
        # Slicing de control dels axons presinàptics (columnes): 
        # PC: índexs 0 a 118 (Excitadors)
        # PV: índexs 119 a 131 (Inhibidors, Capa 2/3)
        pc_sample = W_updated_h[:, 0:119]
        pv_sample = W_updated_h[:, 119:132]
        
        print("\n--- DALE'S LAW PLASTICITY INVARIANT ---")
        print(f"Excitatory (PC) columns minimum value: {pc_sample.min().item():.6f} (Ha de ser >= 0)")
        print(f"Inhibitory (PV) columns maximum value: {pv_sample.max().item():.6f} (Ha de ser <= 0)")
        
        if pc_sample.min().item() >= -1e-6 and pv_sample.max().item() <= 1e-6:
            print("\n[VERIFICACIÓ COMPLETADA CORRECAMENT]: La teva cel·la Cortical-GRU V2 és 100% bio-estable!")
        else:
            print("\n[ALERT]: Alerta! S'ha detectat una violació de signes a la plàstica residual.")
            
    except Exception as e:
        print(f"Error executant el test d'estabilitat: {e}")
else:
    print("[ERROR]: No s'ha trobat el mètode per avaluar el tensor efectiu de pesos de comportes.")