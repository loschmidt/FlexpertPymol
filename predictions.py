from pymol import cmd
import subprocess
import sys
import tempfile
import os
import statistics

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
flexpert_path = os.path.join(PLUGIN_DIR, 'Flexpert', 'Flexpert')
flexpert_script = os.path.join(flexpert_path, 'predict.py')
cache_path = os.path.join(PLUGIN_DIR, 'Flexpert', 'cache')
models_path = os.path.join(cache_path, 'models')
weights_path = os.path.join(models_path, 'weights')

def predict_single_chain(chain_id, color_palette):

    # Create temporary PDB file
    tmp_dir = tempfile.gettempdir()
    tmp_pdb_path = os.path.join(tmp_dir, 'protein.pdb')
    selection = f"chain {chain_id}"
    cmd.save(tmp_pdb_path, selection)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as tmp_results:
        tmp_result_path = tmp_results.name

    try:
        env = os.environ.copy()
        env['INSTALL_PATH'] = PLUGIN_DIR

        # Set Hugging Face cache directories
        hf_home = cache_path
        env['HF_HOME'] = hf_home
        env['TRANSFORMERS_CACHE'] = os.path.join(hf_home, 'transformers')
        env['HF_HUB_CACHE'] = os.path.join(hf_home, 'hub')
        env['HF_DATASETS_CACHE'] = os.path.join(hf_home, 'datasets')
        env['XDG_CACHE_HOME'] = hf_home
        env['MODEL_HOME'] = os.path.join(hf_home, 'models')
        env['PYTHONUTF8'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'

        flexpert_command = [
            sys.executable, flexpert_script,
            '--input_file', tmp_pdb_path,
            '--modality', '3D',
            '--chain', chain_id,
            '--output_file', tmp_result_path]

        print(f"Plugin directory: {PLUGIN_DIR}")
        print(f"Running Flexpert: {flexpert_command}")
        print(f"HF_HOME: {hf_home}")

        # Run Flexpert prediction
        result = subprocess.run(flexpert_command,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=300,
            env=env,
            cwd=PLUGIN_DIR
        )

        print("Flexpert output:")
        print(result.stdout)

        if result.returncode != 0:
            print("Flexpert crashed with ret code: " + str(result.returncode))
            print(result.stderr)
            raise Exception(f"Flexpert failed with error:\n{result.stderr}")

        with open(tmp_result_path, 'r', encoding='utf-8') as f:
            output_text = f.read()

        print(f"Read {len(output_text)} bytes from result file")

        predictions = parse_flexpert_output(output_text, tmp_pdb_path, chain_id)

        if not predictions:
            raise Exception("No predictions parsed from Flexpert output")

        print(f"Applying {len(predictions)} predictions to chain {chain_id}...")
        cmd.alter(
            f"chain {chain_id} and (not hetatm or resn MSE)",
            "b = flexpert_values.get(resi, b)",
            space={'flexpert_values': predictions}
        )

        values = list(predictions.values())
        predicted_min = min(values)
        predicted_max = max(values)
        scale_max = statistics.quantiles(values, n=10)[-1] if len(values) > 1 else predicted_max
        scale_min = 0
        cmd.spectrum("b", color_palette, f"chain {chain_id}", minimum=scale_min, maximum=scale_max)

        print(f"\nPrediction statistics:")
        print(f"  Residues: {len(predictions)}")
        print(f"  Predicted Min: {predicted_min:.3f}")
        print(f"  Predicted Max: {predicted_max:.3f}")
        print(f"  Mean: {sum(values) / len(values):.3f}")
        print(f"  Max on colour scale (90th percentile): {scale_max:.3f}")
        print(f"  Min on colour scale: {scale_min:.3f}")

    finally:
        pass
        # if os.path.exists(tmp_pdb_path):
        #     os.remove(tmp_pdb_path)
        # if os.path.exists(tmp_result_path):
        #     os.remove(tmp_result_path)


def flexpert_residue_positions(pdb_path, chain_id):
    """Residue IDs in the order Flexpert numbers its positions (mirrors
    parse_PDB_biounits in Flexpert/data/scripts/data_utils.py): ATOM records
    plus MSE, one position per residue number from first to last, gaps as None,
    insertion codes as extra positions sorted by code with '_' for none."""
    residues = {}
    with open(pdb_path, encoding='utf-8') as f:
        for line in f:
            if line[:6] == "HETATM" and line[17:20] == "MSE":
                line = "ATOM  " + line[6:]
            if line[:4] != "ATOM":
                continue
            if line[21:22] not in (chain_id, ' '):
                continue
            resi = line[22:27].strip()
            if resi[-1].isalpha():
                number, code = int(resi[:-1]), resi[-1]
            else:
                number, code = int(resi), "_"
            residues.setdefault(number, {}).setdefault(code, resi)

    if not residues:
        return []

    positions = []
    for number in range(min(residues), max(residues) + 1):
        if number in residues:
            positions.extend(residues[number][code] for code in sorted(residues[number]))
        else:
            positions.append(None)
    return positions


def parse_flexpert_output(output_text, pdb_path, chain_id):
    values = []
    for line in output_text.splitlines():
        line = line.strip()
        if not line or line.startswith('>'):
            continue
        values.extend(float(v) for v in line.split(',') if v.strip())

    positions = flexpert_residue_positions(pdb_path, chain_id)

    if len(values) != len(positions):
        raise Exception(
            f"Chain {chain_id}: Flexpert returned {len(values)} values but the structure "
            f"has {len(positions)} positions; cannot map predictions to residues")

    return {resi: value for resi, value in zip(positions, values) if resi is not None}
