"""
Context Representation Experiments - Main Entry Point

Run experiments to compare different ways of representing document context to LLMs.

Usage:
    # Quick comparison of all strategies
    python run_experiments.py path/to/document.xlsx --query "What is the total revenue?"
    
    # Full ablation study
    python run_experiments.py path/to/document.xlsx --ablation full --output results.json
    
    # Specific strategies only
    python run_experiments.py path/to/document.xlsx --strategies rag_chunked outline_with_tools
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

# Add parent dir for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Experiments.experiment_runner import ExperimentRunner, ExperimentConfig, run_quick_comparison
from Experiments.ablation_configs import (
    BASIC_STRATEGY_COMPARISON,
    SUMMARY_ABLATION,
    TOOL_ABLATION,
    RAG_CHUNK_ABLATION,
    RAG_TOPK_ABLATION,
    get_full_ablation_matrix,
    get_standard_query_set
)
from Experiments.evaluation import ResultAnalyzer


def run_basic_comparison(document_path: str, query: str, output_path: str = None):
    """Run basic comparison of all strategies"""
    print("\n" + "="*60)
    print("🧪 BASIC STRATEGY COMPARISON")
    print("="*60)
    
    results = run_quick_comparison(document_path, query)
    
    if output_path:
        results_data = [r.to_dict() for r in results.values()]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, default=str)
        print(f"\n💾 Results saved to {output_path}")
    
    return results


def run_full_ablation(document_path: str, queries: list = None, output_path: str = None):
    """Run full ablation study with all combinations"""
    print("\n" + "="*60)
    print("🧪 FULL ABLATION STUDY")
    print("="*60)
    
    if queries is None:
        queries = [q['query'] for q in get_standard_query_set()[:4]]  # First 4 queries
    
    runner = ExperimentRunner()
    runner.load_document(document_path)
    
    # Get all ablation configurations
    ablation_matrix = get_full_ablation_matrix()
    
    print(f"\n📊 Running {len(ablation_matrix)} configurations x {len(queries)} queries")
    print(f"   Total experiments: {len(ablation_matrix) * len(queries)}")
    
    results = []
    for query in queries:
        print(f"\n📝 Query: {query[:50]}...")
        
        for exp_config in ablation_matrix:
            config = ExperimentConfig(
                name=exp_config['name'],
                description=f"Ablation: {exp_config['name']}",
                include_initial_summary=exp_config['include_summary'],
                include_basic_read_tool=exp_config['include_read_tool']
            )
            
            try:
                result = runner.run_experiment(
                    strategy_name=exp_config['strategy'],
                    query=query,
                    config=config
                )
                results.append(result)
            except Exception as e:
                print(f"⚠️ {exp_config['name']} failed: {e}")
    
    # Save results
    if output_path:
        results_data = [r.to_dict() for r in results]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, default=str)
        print(f"\n💾 Results saved to {output_path}")
    
    # Generate report
    analyzer = ResultAnalyzer([r.to_dict() for r in results])
    report = analyzer.generate_report()
    print("\n" + report)
    
    return results


def run_rag_ablation(document_path: str, query: str, output_path: str = None):
    """Run RAG-specific ablation (chunk sizes, top-k)"""
    print("\n" + "="*60)
    print("🧪 RAG ABLATION STUDY")
    print("="*60)
    
    runner = ExperimentRunner()
    runner.load_document(document_path)
    
    results = []
    
    # Chunk size ablation
    chunk_configs = RAG_CHUNK_ABLATION.get_experiment_matrix()
    print(f"\n📊 Testing {len(chunk_configs)} chunk configurations")
    
    for exp_config in chunk_configs:
        config = ExperimentConfig(name=exp_config['name'])
        
        # Create custom RAG strategy with specific params
        from Experiments.strategies.strategy_rag_chunked import create_strategy
        
        strategy = create_strategy(
            chunk_size=exp_config['extra_params'].get('chunk_size', 1000),
            chunk_overlap=exp_config['extra_params'].get('chunk_overlap', 200)
        )
        strategy.load_document(document_path)
        strategy.create_embeddings()
        
        runner.strategies[f"custom_{exp_config['name']}"] = strategy
        
        try:
            result = runner.run_experiment(
                strategy_name="rag_chunked",
                query=query,
                config=config
            )
            results.append(result)
        except Exception as e:
            print(f"⚠️ {exp_config['name']} failed: {e}")
    
    # Top-k ablation
    topk_configs = RAG_TOPK_ABLATION.get_experiment_matrix()
    print(f"\n📊 Testing {len(topk_configs)} top-k configurations")
    
    for exp_config in topk_configs:
        config = ExperimentConfig(name=exp_config['name'])
        
        from Experiments.strategies.strategy_rag_chunked import create_strategy
        
        strategy = create_strategy(
            top_k=exp_config['extra_params'].get('top_k', 10)
        )
        strategy.load_document(document_path)
        strategy.create_embeddings()
        
        try:
            result = runner.run_experiment(
                strategy_name="rag_chunked",
                query=query,
                config=config
            )
            results.append(result)
        except Exception as e:
            print(f"⚠️ {exp_config['name']} failed: {e}")
    
    if output_path:
        results_data = [r.to_dict() for r in results]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, default=str)
        print(f"\n💾 Results saved to {output_path}")
    
    return results


def analyze_results(results_path: str, output_csv: str = None):
    """Analyze saved results and generate report"""
    print("\n" + "="*60)
    print("📊 ANALYZING RESULTS")
    print("="*60)
    
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    analyzer = ResultAnalyzer(results)
    
    # Print report
    report = analyzer.generate_report()
    print("\n" + report)
    
    # Export to CSV if requested
    if output_csv:
        analyzer.export_to_csv(output_csv)
    
    return analyzer


def main():
    parser = argparse.ArgumentParser(
        description="Run context representation experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Quick comparison
    python run_experiments.py document.xlsx -q "What is the revenue?"
    
    # Full ablation study
    python run_experiments.py document.xlsx --ablation full -o results.json
    
    # RAG-specific ablation
    python run_experiments.py document.xlsx --ablation rag -q "Summarize the document"
    
    # Analyze saved results
    python run_experiments.py --analyze results.json --csv results.csv
        """
    )
    
    parser.add_argument("document", nargs='?', help="Path to document (xlsx, docx, pptx)")
    
    parser.add_argument("-q", "--query", default="Summarize the main content of this document",
                       help="Query to test")
    
    parser.add_argument("-s", "--strategies", nargs="+",
                       choices=["full_compressed", "rag_chunked", "full_with_tools", "outline_with_tools"],
                       help="Specific strategies to test")
    
    parser.add_argument("--ablation", choices=["basic", "summary", "tool", "rag", "full"],
                       help="Type of ablation study to run")
    
    parser.add_argument("-o", "--output", help="Output JSON file for results")
    
    parser.add_argument("--analyze", help="Analyze existing results file")
    
    parser.add_argument("--csv", help="Export analysis to CSV")
    
    args = parser.parse_args()
    
    # Handle analyze mode
    if args.analyze:
        analyze_results(args.analyze, args.csv)
        return
    
    # Require document for other modes
    if not args.document:
        parser.error("Document path required (or use --analyze)")
    
    # Ensure document exists
    if not Path(args.document).exists():
        parser.error(f"Document not found: {args.document}")
    
    # Set default output path
    if not args.output:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"experiment_results_{timestamp}.json"
    
    # Run appropriate experiment type
    if args.ablation == "full":
        run_full_ablation(args.document, output_path=args.output)
    elif args.ablation == "rag":
        run_rag_ablation(args.document, args.query, output_path=args.output)
    elif args.ablation == "summary":
        # Run with/without summary for all strategies
        runner = ExperimentRunner()
        runner.load_document(args.document)
        runner.run_ablation_study(args.query, strategies=args.strategies)
        runner.save_results(args.output)
    else:
        # Basic comparison
        run_basic_comparison(args.document, args.query, output_path=args.output)


if __name__ == "__main__":
    main()
