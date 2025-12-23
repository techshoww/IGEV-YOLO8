import json
import argparse

def parse_and_filter_table(file_path, cosine_threshold=0.98):
    """
    Parses the table from the provided text file and filters rows based on the cosine value.

    Args:
        file_path (str): Path to the text file containing the table.
        cosine_threshold (float): The threshold value for the Cosin column.

    Returns:
        list: A list of tuples containing (Operator, Type) for rows where Cosin < threshold.
    """
    results = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return results
    except UnicodeDecodeError:
        # Fallback to other encodings if utf-8 fails
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                content = f.read()
        except UnicodeDecodeError:
            print(f"Error: Could not decode file '{file_path}' with common encodings.")
            return results

    # Split the content into lines
    lines = content.split('\n')

    for line in lines:
        # Identify data rows that start and end with '│'
        # Example: │ /head/Exp_1 │ AxQuantizedExp │ ... │ 0.89918 │ ...
        if line.startswith('│') and line.endswith('│'):
            # Split the line by the pipe character
            parts = line.split('│')
            # We need at least 9 parts to get the Operator (index 1), Type (index 2), and Cosin (index 7)
            # After splitting: ['', ' Operator ', ' Type ', ..., ' Cosin ', ' MSE ', '']
            if len(parts) >= 9:
                # Extract Operator (1st data column, index 1 after split, then strip)
                operator = parts[1].strip()
                # Extract Type (2nd data column, index 2 after split, then strip)
                type_name = parts[2].strip()
                # Extract Cosin value (7th data column, index 7 after split, then strip)
                cosin_str = parts[7].strip()
                
                # The Cosin field might sometimes be a single number or contain multiple
                # (e.g., "0.99953 │ 0.00151" or just "0.89918").
                # We take the first part if it's a number.
                cosin_val_str = cosin_str.split()[0] if cosin_str.split() else ""
                
                try:
                    cosin_val = float(cosin_val_str)
                    if cosin_val < cosine_threshold:
                        results.append((operator, type_name))
                        print(f"Operator: {operator}, Type: {type_name} (Cosin: {cosin_val})")
                except ValueError:
                    # If the value cannot be converted to float, skip the row
                    print(f"Warning: Could not convert Cosin value '{cosin_val_str}' to float in row: {line.strip()}")
                    continue
            else:
                # Optional: Print a debug message if a line looks like a data row but doesn't have enough parts
                # print(f"Debug: Line has insufficient parts ({len(parts)}): {line.strip()}")
                continue

    return results

def group_results_by_type(results):
    """
    Groups the results by Type.

    Args:
        results (list): A list of tuples (Operator, Type).

    Returns:
        dict: A dictionary where keys are Type names and values are lists of Operator names.
    """
    grouped = {}
    for operator, type_name in results:
        if type_name not in grouped:
            grouped[type_name] = []
        grouped[type_name].append(operator)
    return grouped

def generate_json_output(grouped_results, output_file_path):
    """
    Generates the required JSON structure and writes it to a file.
    Uses placeholder data types as requested.

    Args:
        grouped_results (dict): The results grouped by Type.
        output_file_path (str): The path to the output JSON file.
    """
    layer_configs = []
    placeholder_types = ["U16", "S32"] # Placeholder data types as requested
    type_idx = 0
    
    for type_name, operators in grouped_results.items():
        # Assign placeholder data type, cycling through the list if needed
        data_type = placeholder_types[type_idx % len(placeholder_types)]
        type_idx += 1
        
        layer_config_entry = {
            "layer_names": sorted(operators), # Sort for consistency
            "data_type": data_type # Use placeholder
        }
        layer_configs.append(layer_config_entry)

    # Create the final dictionary structure
    output_dict = {
        "layer_configs": layer_configs
    }

    # Write the dictionary to a JSON file
    try:
        with open(output_file_path, 'w', encoding='utf-8') as json_file:
            json.dump(output_dict, json_file, indent=2, ensure_ascii=False)
        print(f"\nJSON output successfully written to {output_file_path}")
    except IOError as e:
        print(f"Error writing JSON file: {e}")

def main():
    parser = argparse.ArgumentParser(description="Parse a table file and generate a JSON configuration for layers with Cosin < threshold.")
    parser.add_argument("input_file", help="Path to the input text file containing the table.")
    parser.add_argument("--threshold", type=float, default=0.985, help="Cosine threshold (default: 0.98).")
    parser.add_argument("--output", type=str, default="layer_configs_output.json", help="Output JSON file path (default: layer_configs_output.json).")
    
    args = parser.parse_args()

    print(f"Looking for rows with Cosin < {args.threshold} in file: {args.input_file}\n")
    filtered_results = parse_and_filter_table(args.input_file, args.threshold)

    print("\n--- Summary of Operators with Cosin < threshold ---")
    if not filtered_results:
        print("No rows found with Cosin value less than the threshold.")
    else:
        # Print the final list as requested in the original query
        print("\nFinal list:")
        for op, typ in filtered_results:
            print(f"Operator: {op}, Type: {typ}")
        
        print("\nGrouping results by Type...")
        grouped_results = group_results_by_type(filtered_results)
        
        print("Generating JSON output...")
        generate_json_output(grouped_results, args.output)
    
    print("---------------------------------------------")

if __name__ == "__main__":
    main()