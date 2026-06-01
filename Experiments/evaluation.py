"""
Evaluation Framework

Metrics and utilities for evaluating and comparing experiment results.
Supports both automated metrics and human evaluation.
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict, field
from collections import defaultdict
import statistics


@dataclass
class EvaluationMetrics:
    """Metrics for evaluating a single response"""
    
    # Response quality (0-1 scores)
    relevance_score: float = 0.0  # How relevant is the response to the query
    completeness_score: float = 0.0  # Does it fully answer the question
    accuracy_score: float = 0.0  # Is the information correct
    coherence_score: float = 0.0  # Is the response well-structured
    
    # Efficiency metrics
    response_time_seconds: float = 0.0
    num_tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    
    # Derived metrics
    tokens_per_second: float = 0.0
    cost_estimate_usd: float = 0.0
    
    # Human evaluation (optional)
    human_rating: Optional[float] = None  # 1-5 scale
    human_notes: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @property
    def overall_quality_score(self) -> float:
        """Weighted average of quality scores"""
        weights = {
            'relevance': 0.3,
            'completeness': 0.3,
            'accuracy': 0.25,
            'coherence': 0.15
        }
        return (
            weights['relevance'] * self.relevance_score +
            weights['completeness'] * self.completeness_score +
            weights['accuracy'] * self.accuracy_score +
            weights['coherence'] * self.coherence_score
        )
    
    @property
    def efficiency_score(self) -> float:
        """Combined efficiency metric (higher is better)"""
        # Normalize: faster is better, fewer tokens is better
        time_score = max(0, 1 - self.response_time_seconds / 60)  # Penalize > 60s
        token_score = max(0, 1 - self.input_tokens / 100000)  # Penalize > 100k tokens
        tool_score = max(0, 1 - self.num_tool_calls / 20)  # Penalize > 20 tool calls
        
        return (time_score + token_score + tool_score) / 3


@dataclass 
class ComparisonResult:
    """Results comparing multiple strategies/experiments"""
    query: str
    document: str
    
    # Per-strategy results
    results: Dict[str, EvaluationMetrics] = field(default_factory=dict)
    
    # Rankings
    quality_ranking: List[str] = field(default_factory=list)
    efficiency_ranking: List[str] = field(default_factory=list)
    overall_ranking: List[str] = field(default_factory=list)
    
    # Winner analysis
    best_quality: str = ""
    best_efficiency: str = ""
    best_overall: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "document": self.document,
            "results": {k: v.to_dict() for k, v in self.results.items()},
            "quality_ranking": self.quality_ranking,
            "efficiency_ranking": self.efficiency_ranking,
            "overall_ranking": self.overall_ranking,
            "best_quality": self.best_quality,
            "best_efficiency": self.best_efficiency,
            "best_overall": self.best_overall
        }


class ResponseEvaluator:
    """
    Evaluates response quality using various methods.
    
    Supports:
    - Heuristic-based evaluation
    - LLM-as-judge evaluation
    - Human evaluation collection
    """
    
    def __init__(self, llm_client=None):
        self.llm_client = llm_client
    
    def evaluate_response(
        self,
        query: str,
        response: str,
        ground_truth: Optional[str] = None,
        document_content: Optional[str] = None,
        use_llm_judge: bool = False
    ) -> EvaluationMetrics:
        """Evaluate a single response"""
        
        metrics = EvaluationMetrics()
        
        # Heuristic evaluation
        metrics.relevance_score = self._heuristic_relevance(query, response)
        metrics.completeness_score = self._heuristic_completeness(query, response)
        metrics.coherence_score = self._heuristic_coherence(response)
        
        # Accuracy requires ground truth or LLM judge
        if ground_truth:
            metrics.accuracy_score = self._compare_to_ground_truth(response, ground_truth)
        elif use_llm_judge and self.llm_client:
            llm_scores = self._llm_judge_evaluate(query, response, document_content)
            metrics.relevance_score = llm_scores.get('relevance', metrics.relevance_score)
            metrics.completeness_score = llm_scores.get('completeness', metrics.completeness_score)
            metrics.accuracy_score = llm_scores.get('accuracy', 0.5)
            metrics.coherence_score = llm_scores.get('coherence', metrics.coherence_score)
        
        return metrics
    
    def _heuristic_relevance(self, query: str, response: str) -> float:
        """Heuristic relevance score based on keyword overlap"""
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        
        # Remove common words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'what', 'how', 'why', 'when', 'where', 'this', 'that'}
        query_words -= stop_words
        response_words -= stop_words
        
        if not query_words:
            return 0.5
        
        overlap = len(query_words & response_words) / len(query_words)
        return min(1.0, overlap * 1.5)  # Boost and cap at 1.0
    
    def _heuristic_completeness(self, query: str, response: str) -> float:
        """Heuristic completeness based on response length and structure"""
        
        # Length-based score
        word_count = len(response.split())
        if word_count < 10:
            length_score = 0.2
        elif word_count < 50:
            length_score = 0.5
        elif word_count < 200:
            length_score = 0.8
        else:
            length_score = 1.0
        
        # Structure-based score (lists, paragraphs, etc.)
        has_structure = (
            '\n' in response or
            response.count('.') > 2 or
            '-' in response or
            any(c.isdigit() for c in response[:50])
        )
        structure_score = 0.7 if has_structure else 0.5
        
        # Check for hedging/uncertainty
        hedging_phrases = ['i don\'t know', 'not sure', 'cannot determine', 'no information']
        has_hedging = any(phrase in response.lower() for phrase in hedging_phrases)
        hedging_penalty = 0.3 if has_hedging else 0
        
        return max(0, (length_score + structure_score) / 2 - hedging_penalty)
    
    def _heuristic_coherence(self, response: str) -> float:
        """Heuristic coherence based on text structure"""
        
        # Check sentence structure
        sentences = response.split('.')
        avg_sentence_length = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        
        # Good sentences are 10-25 words
        if 10 <= avg_sentence_length <= 25:
            sentence_score = 1.0
        elif 5 <= avg_sentence_length <= 40:
            sentence_score = 0.7
        else:
            sentence_score = 0.4
        
        # Check for logical connectors
        connectors = ['therefore', 'however', 'additionally', 'furthermore', 'first', 'second', 'finally']
        has_connectors = any(c in response.lower() for c in connectors)
        connector_score = 0.8 if has_connectors else 0.6
        
        # Check for repetition (bad)
        words = response.lower().split()
        unique_ratio = len(set(words)) / max(len(words), 1)
        repetition_score = unique_ratio
        
        return (sentence_score + connector_score + repetition_score) / 3
    
    def _compare_to_ground_truth(self, response: str, ground_truth: str) -> float:
        """Compare response to ground truth"""
        response_lower = response.lower()
        truth_lower = ground_truth.lower()
        
        # Extract key facts from ground truth
        truth_sentences = [s.strip() for s in truth_lower.split('.') if s.strip()]
        
        matched = 0
        for sentence in truth_sentences:
            # Check if key words from truth appear in response
            key_words = [w for w in sentence.split() if len(w) > 4]
            if key_words:
                matches = sum(1 for w in key_words if w in response_lower)
                if matches / len(key_words) > 0.5:
                    matched += 1
        
        return matched / max(len(truth_sentences), 1)
    
    def _llm_judge_evaluate(
        self,
        query: str,
        response: str,
        document_content: Optional[str] = None
    ) -> Dict[str, float]:
        """Use LLM as judge to evaluate response quality"""
        
        if not self.llm_client:
            return {}
        
        judge_prompt = f"""Evaluate the following response to a query about a document.

Query: {query}

Response: {response}

{f'Document excerpt: {document_content[:2000]}...' if document_content else ''}

Rate each dimension from 0.0 to 1.0:
1. Relevance: How relevant is the response to the query?
2. Completeness: Does it fully answer the question?
3. Accuracy: Is the information likely correct based on the response?
4. Coherence: Is the response well-structured and clear?

Respond in JSON format:
{{"relevance": 0.X, "completeness": 0.X, "accuracy": 0.X, "coherence": 0.X}}"""

        try:
            response = self.llm_client.send_request(
                model_name="dev-gpt-4o-2024-05-13-chat-completions",
                request={
                    "messages": [{"role": "user", "content": judge_prompt}],
                    "max_tokens": 200,
                    "temperature": 0
                },
                endpoint="chat"
            )
            
            content = response['choices'][0]['message']['content']
            # Extract JSON from response
            json_match = re.search(r'\{[^}]+\}', content)
            if json_match:
                scores = json.loads(json_match.group())
                return {k: float(v) for k, v in scores.items()}
        except Exception as e:
            print(f"LLM judge error: {e}")
        
        return {}


class ResultAnalyzer:
    """
    Analyzes and compares experiment results across strategies.
    """
    
    def __init__(self, results: List[Dict[str, Any]]):
        """Initialize with list of experiment results"""
        self.results = results
        self.evaluator = ResponseEvaluator()
    
    def get_strategy_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get summary statistics per strategy"""
        strategy_results = defaultdict(list)
        
        for result in self.results:
            strategy = result.get('strategy_name', 'unknown')
            strategy_results[strategy].append(result)
        
        summaries = {}
        for strategy, results in strategy_results.items():
            times = [r['total_time_seconds'] for r in results]
            tool_calls = [r['num_tool_calls'] for r in results]
            successes = [r['success'] for r in results]
            
            summaries[strategy] = {
                'count': len(results),
                'success_rate': sum(successes) / len(successes) if successes else 0,
                'avg_time': statistics.mean(times) if times else 0,
                'std_time': statistics.stdev(times) if len(times) > 1 else 0,
                'avg_tool_calls': statistics.mean(tool_calls) if tool_calls else 0,
                'min_time': min(times) if times else 0,
                'max_time': max(times) if times else 0
            }
        
        return summaries
    
    def get_ablation_analysis(self) -> Dict[str, Any]:
        """Analyze impact of ablations (summary, read_tool)"""
        ablation_results = {
            'summary_impact': {'with': [], 'without': []},
            'read_tool_impact': {'with': [], 'without': []}
        }
        
        for result in self.results:
            config = result.get('config', {})
            time = result.get('total_time_seconds', 0)
            success = result.get('success', False)
            
            # Summary ablation
            if config.get('include_initial_summary', False):
                ablation_results['summary_impact']['with'].append({'time': time, 'success': success})
            else:
                ablation_results['summary_impact']['without'].append({'time': time, 'success': success})
            
            # Read tool ablation
            if config.get('include_basic_read_tool', False):
                ablation_results['read_tool_impact']['with'].append({'time': time, 'success': success})
            else:
                ablation_results['read_tool_impact']['without'].append({'time': time, 'success': success})
        
        # Calculate statistics
        analysis = {}
        for ablation_name, groups in ablation_results.items():
            analysis[ablation_name] = {}
            for group_name, data in groups.items():
                if data:
                    times = [d['time'] for d in data]
                    successes = [d['success'] for d in data]
                    analysis[ablation_name][group_name] = {
                        'count': len(data),
                        'avg_time': statistics.mean(times),
                        'success_rate': sum(successes) / len(successes)
                    }
        
        return analysis
    
    def compare_queries(self) -> Dict[str, Dict[str, Any]]:
        """Compare results across different queries"""
        query_results = defaultdict(list)
        
        for result in self.results:
            query = result.get('query', 'unknown')
            query_results[query].append(result)
        
        comparisons = {}
        for query, results in query_results.items():
            best_time = min(r['total_time_seconds'] for r in results)
            best_strategy = [r['strategy_name'] for r in results 
                          if r['total_time_seconds'] == best_time][0]
            
            comparisons[query[:50] + '...'] = {
                'num_strategies_tested': len(results),
                'best_strategy': best_strategy,
                'best_time': best_time,
                'strategies': {r['strategy_name']: {
                    'time': r['total_time_seconds'],
                    'tool_calls': r['num_tool_calls'],
                    'success': r['success']
                } for r in results}
            }
        
        return comparisons
    
    def generate_report(self) -> str:
        """Generate a human-readable analysis report"""
        report_parts = [
            "=" * 60,
            "CONTEXT REPRESENTATION EXPERIMENT REPORT",
            "=" * 60,
            ""
        ]
        
        # Overview
        report_parts.append("## Overview")
        report_parts.append(f"Total experiments: {len(self.results)}")
        successful = sum(1 for r in self.results if r.get('success', False))
        report_parts.append(f"Successful: {successful} ({100*successful/len(self.results):.1f}%)")
        report_parts.append("")
        
        # Strategy summary
        report_parts.append("## Strategy Summary")
        summaries = self.get_strategy_summary()
        for strategy, stats in summaries.items():
            report_parts.append(f"\n### {strategy}")
            report_parts.append(f"  Experiments: {stats['count']}")
            report_parts.append(f"  Success rate: {stats['success_rate']*100:.1f}%")
            report_parts.append(f"  Avg time: {stats['avg_time']:.2f}s (±{stats['std_time']:.2f}s)")
            report_parts.append(f"  Avg tool calls: {stats['avg_tool_calls']:.1f}")
        
        # Ablation analysis
        report_parts.append("\n## Ablation Analysis")
        ablation = self.get_ablation_analysis()
        
        for ablation_name, groups in ablation.items():
            report_parts.append(f"\n### {ablation_name.replace('_', ' ').title()}")
            for group_name, stats in groups.items():
                report_parts.append(f"  {group_name}: {stats.get('count', 0)} experiments")
                report_parts.append(f"    Avg time: {stats.get('avg_time', 0):.2f}s")
                report_parts.append(f"    Success rate: {stats.get('success_rate', 0)*100:.1f}%")
        
        # Recommendations
        report_parts.append("\n## Recommendations")
        
        # Find best strategy by time
        best_time_strategy = min(summaries.items(), key=lambda x: x[1]['avg_time'])
        report_parts.append(f"  Fastest strategy: {best_time_strategy[0]} ({best_time_strategy[1]['avg_time']:.2f}s)")
        
        # Find best strategy by success rate
        best_success_strategy = max(summaries.items(), key=lambda x: x[1]['success_rate'])
        report_parts.append(f"  Most reliable: {best_success_strategy[0]} ({best_success_strategy[1]['success_rate']*100:.1f}%)")
        
        report_parts.append("")
        report_parts.append("=" * 60)
        
        return "\n".join(report_parts)
    
    def export_to_csv(self, output_path: str):
        """Export results to CSV for further analysis"""
        import csv
        
        fieldnames = [
            'experiment_name', 'strategy_name', 'query', 'success',
            'total_time_seconds', 'num_tool_calls', 'input_tokens_estimate',
            'output_tokens_estimate', 'include_summary', 'include_read_tool'
        ]
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in self.results:
                config = result.get('config', {})
                writer.writerow({
                    'experiment_name': result.get('experiment_name', ''),
                    'strategy_name': result.get('strategy_name', ''),
                    'query': result.get('query', '')[:100],
                    'success': result.get('success', False),
                    'total_time_seconds': result.get('total_time_seconds', 0),
                    'num_tool_calls': result.get('num_tool_calls', 0),
                    'input_tokens_estimate': result.get('input_tokens_estimate', 0),
                    'output_tokens_estimate': result.get('output_tokens_estimate', 0),
                    'include_summary': config.get('include_initial_summary', False),
                    'include_read_tool': config.get('include_basic_read_tool', False)
                })
        
        print(f"Exported results to {output_path}")


def load_and_analyze(results_path: str) -> ResultAnalyzer:
    """Load results from JSON and create analyzer"""
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    return ResultAnalyzer(results)
