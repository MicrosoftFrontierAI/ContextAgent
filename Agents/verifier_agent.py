#!/usr/bin/env python3
"""
Verifier Agent

A GPT-powered agent that verifies task and rubric quality:
1. Checks if the task specification is complete and actionable
2. Validates that rubric criteria are checkable
3. Simulates whether a workbook can be created from the task
4. Provides detailed feedback and improvement suggestions

Usage:
    python verifier_agent.py <task_json_file> [rubric_json_file]
    python verifier_agent.py --batch <output_directory>
"""

import sys
import os
import json
import time
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from substrate import LLMClient

# Rate limit retry settings
RATE_LIMIT_WAIT_SECONDS = 60
MAX_RATE_LIMIT_RETRIES = 3


# ============================================================================
# VERIFICATION TOOLS
# ============================================================================

class TaskVerifier:
    """Tools for verifying task and rubric quality"""
    
    def __init__(self, task_path: str, rubric_path: str = None):
        self.task_path = Path(task_path)
        self.rubric_path = Path(rubric_path) if rubric_path else None
        
        # Auto-detect rubric if not provided
        if not self.rubric_path:
            task_name = self.task_path.stem.replace('task_', '')
            potential_rubric = self.task_path.parent / f"rubric_{task_name}.json"
            if potential_rubric.exists():
                self.rubric_path = potential_rubric
        
        self.task = None
        self.rubric = None
        self.issues = []
        self.warnings = []
        
    def load_task(self) -> Dict[str, Any]:
        """Load and return the task JSON"""
        if not self.task_path.exists():
            return {"error": f"Task file not found: {self.task_path}"}
        
        try:
            with open(self.task_path, 'r', encoding='utf-8') as f:
                self.task = json.load(f)
            return {
                "status": "loaded",
                "task_id": self.task.get('task_id', 'unknown'),
                "title": self.task.get('title', 'Untitled'),
                "difficulty": self.task.get('difficulty', 'unknown'),
                "sheets_count": len(self.task.get('sheets_to_create', [])),
                "sheets": [s.get('name', 'unnamed') for s in self.task.get('sheets_to_create', [])]
            }
        except json.JSONDecodeError as e:
            return {"error": f"Invalid JSON in task file: {e}"}
    
    def load_rubric(self) -> Dict[str, Any]:
        """Load and return the rubric JSON"""
        if not self.rubric_path or not self.rubric_path.exists():
            return {"error": "Rubric file not found", "rubric_path": str(self.rubric_path)}
        
        try:
            with open(self.rubric_path, 'r', encoding='utf-8') as f:
                self.rubric = json.load(f)
            
            # Group criteria by category
            categories = {}
            for c in self.rubric.get('criteria', []):
                cat = c.get('category', 'Other')
                if cat not in categories:
                    categories[cat] = 0
                categories[cat] += 1
            
            return {
                "status": "loaded",
                "rubric_id": self.rubric.get('rubric_id', 'unknown'),
                "total_points": self.rubric.get('total_points', 0),
                "criteria_count": len(self.rubric.get('criteria', [])),
                "categories": categories
            }
        except json.JSONDecodeError as e:
            return {"error": f"Invalid JSON in rubric file: {e}"}
    
    def check_task_completeness(self) -> Dict[str, Any]:
        """Provide raw task data for GPT-5 to judge completeness"""
        if not self.task:
            return {"error": "Task not loaded. Call load_task first."}
        
        # Just collect raw facts - let GPT-5 judge quality
        sheets = self.task.get('sheets_to_create', [])
        
        # Collect sheet details
        sheet_details = []
        for sheet in sheets:
            sheet_info = {
                "name": sheet.get('name', ''),
                "has_description": bool(sheet.get('description')),
                "description_length": len(sheet.get('description', '')),
                "field_count": len(sheet.get('required_fields', [])),
                "formula_count": len(sheet.get('required_formulas', [])),
                "fields": []
            }
            for field in sheet.get('required_fields', []):
                sheet_info["fields"].append({
                    "field_name": field.get('field_name', ''),
                    "field_type": field.get('field_type', ''),
                    "has_example": bool(field.get('example_value')),
                    "has_cell_ref": bool(field.get('cell_reference'))
                })
            sheet_details.append(sheet_info)
        
        # Check for financial model components
        sheet_names_lower = [s.get('name', '').lower() for s in sheets]
        
        return {
            "title": self.task.get('title', ''),
            "title_length": len(self.task.get('title', '')),
            "difficulty": self.task.get('difficulty', ''),
            "has_description": bool(self.task.get('description')),
            "sheet_count": len(sheets),
            "sheets": sheet_details,
            "has_income_statement": any('income' in n or 'is' == n or ' is' in n for n in sheet_names_lower),
            "has_balance_sheet": any('balance' in n or 'bs' == n or ' bs' in n for n in sheet_names_lower),
            "has_cash_flow": any('cash' in n or 'cf' == n or ' cf' in n for n in sheet_names_lower),
            "note": "GPT-5 should judge if this task is complete enough for a student to create the workbook"
        }
    
    def check_rubric_quality(self) -> Dict[str, Any]:
        """Provide raw rubric data for GPT-5 to judge quality - NO code-based scoring"""
        if not self.rubric:
            return {"error": "Rubric not loaded. Call load_rubric first."}
        
        criteria = self.rubric.get('criteria', [])
        if not criteria:
            return {"total_criteria": 0, "criteria_details": [], "note": "Rubric has no criteria defined"}
        
        # Collect raw data about each criterion for GPT-5 to judge
        criteria_details = []
        categories = {}
        
        for c in criteria:
            criterion_text = c.get('criterion', '')
            check_type = c.get('check_type', '')
            sheet_name = c.get('sheet_name', '')
            cell_or_range = c.get('cell_or_range', '')
            expected = c.get('expected', '')
            points = c.get('points', 0)
            category = c.get('category', 'Other')
            
            # Track categories
            categories[category] = categories.get(category, 0) + 1
            
            # Provide raw info - let GPT-5 judge
            criteria_details.append({
                "criterion_text": criterion_text,
                "check_type": check_type if check_type else "(not specified)",
                "sheet_name": sheet_name if sheet_name else "(not specified)",
                "cell_or_range": cell_or_range if cell_or_range else "(not specified)",
                "has_expected_value": bool(expected),
                "expected_preview": str(expected)[:100] if expected else "(none)",
                "points": points,
                "category": category
            })
        
        # Calculate total points
        total_points = sum(c.get('points', 0) for c in criteria)
        
        return {
            "total_criteria": len(criteria),
            "total_points": total_points,
            "categories": categories,
            "criteria_details": criteria_details[:20],  # First 20 for review
            "additional_criteria_count": max(0, len(criteria) - 20),
            "note": "GPT-5 should judge: Are criteria specific enough? Are they checkable? Is there enough detail for automated grading?"
        }
    
    def simulate_workbook_creation(self) -> Dict[str, Any]:
        """Provide raw data about task clarity for GPT-5 to judge if student could create workbook"""
        if not self.task:
            return {"error": "Task not loaded. Call load_task first."}
        
        sheets = self.task.get('sheets_to_create', [])
        
        # Collect raw sheet data for GPT-5 to judge
        sheets_analysis = []
        for sheet in sheets:
            sheet_name = sheet.get('name', 'Unknown')
            description = sheet.get('description', '')
            fields = sheet.get('required_fields', [])
            formulas = sheet.get('required_formulas', [])
            
            # Analyze fields
            fields_info = []
            for field in fields[:10]:  # First 10 fields
                fields_info.append({
                    "name": field.get('field_name', '(unnamed)'),
                    "type": field.get('field_type', '(unspecified)'),
                    "has_example": bool(field.get('example_value', ''))
                })
            
            sheets_analysis.append({
                "sheet_name": sheet_name,
                "has_description": bool(description),
                "description_length": len(description) if description else 0,
                "fields_count": len(fields),
                "fields_sample": fields_info,
                "formulas_count": len(formulas) if formulas else 0,
                "formulas_sample": formulas[:5] if formulas else []
            })
        
        # Check cross-sheet dependencies
        sheet_names = [s.get('name', '').lower() for s in sheets]
        
        return {
            "total_sheets": len(sheets),
            "sheets_analysis": sheets_analysis,
            "sheet_names": [s.get('name', '') for s in sheets],
            "task_context": self.task.get('context', '')[:500] if self.task.get('context') else "(no context)",
            "note": "GPT-5 should judge: Could a student actually create this workbook from these instructions? Is there enough detail?"
        }
    
    def check_task_rubric_alignment(self) -> Dict[str, Any]:
        """Provide raw alignment data for GPT-5 to judge task-rubric consistency"""
        if not self.task or not self.rubric:
            return {"error": "Both task and rubric must be loaded first"}
        
        # Get task sheets
        task_sheets = {s.get('name', ''): s for s in self.task.get('sheets_to_create', [])}
        
        # Get sheets referenced in rubric
        rubric_sheets = set()
        criteria_by_sheet = {}
        for c in self.rubric.get('criteria', []):
            sheet = c.get('sheet_name', '')
            if sheet:
                rubric_sheets.add(sheet)
                if sheet not in criteria_by_sheet:
                    criteria_by_sheet[sheet] = 0
                criteria_by_sheet[sheet] += 1
        
        # Identify coverage gaps
        task_sheet_names = set(task_sheets.keys())
        sheets_in_task_only = task_sheet_names - rubric_sheets
        sheets_in_rubric_only = rubric_sheets - task_sheet_names
        sheets_in_both = task_sheet_names & rubric_sheets
        
        # Count task fields vs rubric criteria
        task_fields_by_sheet = {}
        for sheet_name, sheet in task_sheets.items():
            fields = sheet.get('required_fields', [])
            task_fields_by_sheet[sheet_name] = len(fields)
        
        return {
            "task_sheets": list(task_sheet_names),
            "rubric_sheets": list(rubric_sheets),
            "sheets_in_both": list(sheets_in_both),
            "sheets_only_in_task": list(sheets_in_task_only),
            "sheets_only_in_rubric": list(sheets_in_rubric_only),
            "task_fields_by_sheet": task_fields_by_sheet,
            "rubric_criteria_by_sheet": criteria_by_sheet,
            "total_task_fields": sum(task_fields_by_sheet.values()),
            "total_rubric_criteria": len(self.rubric.get('criteria', [])),
            "note": "GPT-5 should judge: Does the rubric adequately cover the task requirements? Are there mismatches?"
        }
    
    def get_full_task_details(self) -> Dict[str, Any]:
        """Get full task details for LLM analysis"""
        if not self.task:
            return {"error": "Task not loaded"}
        return self.task
    
    def get_full_rubric_details(self) -> Dict[str, Any]:
        """Get full rubric details for LLM analysis"""
        if not self.rubric:
            return {"error": "Rubric not loaded"}
        return self.rubric
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """Generate a raw summary of files being verified - no code-based judgments"""
        return {
            "task_file": str(self.task_path),
            "rubric_file": str(self.rubric_path) if self.rubric_path else None,
            "task_loaded": self.task is not None,
            "rubric_loaded": self.rubric is not None,
            "note": "GPT-5 should make the final PASS/FAIL judgment based on all tool results"
        }


# ============================================================================
# TOOL DEFINITIONS FOR GPT
# ============================================================================

VERIFIER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "load_task",
            "description": "Load the task JSON file and get basic information",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "load_rubric",
            "description": "Load the rubric JSON file and get basic information",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_task_completeness",
            "description": "Get RAW task data for YOUR analysis. Returns sheet info, field counts, descriptions. YOU decide if it's complete enough.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_rubric_quality",
            "description": "Get RAW rubric data for YOUR analysis. Returns criteria details, check types, cell references. YOU decide if quality is acceptable.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_workbook_creation",
            "description": "Get RAW data about task clarity. Returns sheet details, field info, formula counts. YOU decide if a student could create it.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_task_rubric_alignment",
            "description": "Get RAW alignment data. Returns which sheets are covered, field vs criteria counts. YOU decide if alignment is acceptable.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_task_details",
            "description": "Get the complete task JSON for detailed analysis",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_rubric_details",
            "description": "Get the complete rubric JSON for detailed analysis",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_summary_report",
            "description": "Get file info summary. YOU make the final judgment.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "submit_verification_result",
            "description": "Submit YOUR final verdict. YOU are the sole judge - decide task_score, rubric_score, and overall_verdict based on your analysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "overall_verdict": {
                        "type": "string",
                        "enum": ["PASS", "PASS_WITH_WARNINGS", "NEEDS_IMPROVEMENT", "FAIL"],
                        "description": "YOUR verdict: PASS (>=75 avg score), PASS_WITH_WARNINGS (minor issues), NEEDS_IMPROVEMENT (<60), FAIL (critical flaws)"
                    },
                    "task_score": {
                        "type": "integer",
                        "description": "YOUR score for task quality (0-100). Judge: clarity, completeness, actionability"
                    },
                    "rubric_score": {
                        "type": "integer",
                        "description": "YOUR score for rubric quality (0-100). Judge: specificity, checkability, coverage"
                    },
                    "can_student_complete": {
                        "type": "boolean",
                        "description": "YOUR judgment: Can a student create this workbook from the task alone?"
                    },
                    "can_auto_grade": {
                        "type": "boolean",
                        "description": "YOUR judgment: Can rubric criteria be automatically checked?"
                    },
                    "key_issues": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Issues YOU identified that need fixing"
                    },
                    "recommendations": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "YOUR specific recommendations for improvement"
                    },
                    "summary": {
                        "type": "string",
                        "description": "YOUR brief summary of the verification"
                    }
                },
                "required": ["overall_verdict", "task_score", "rubric_score", "can_student_complete", "can_auto_grade", "summary"]
            }
        }
    }
]


# ============================================================================
# VERIFIER AGENT CLASS
# ============================================================================

class VerifierAgent:
    """GPT-powered agent for verifying task and rubric quality"""
    
    def __init__(self, task_path: str, rubric_path: str = None):
        self.verifier = TaskVerifier(task_path, rubric_path)
        self.client = LLMClient()
        self.conversation_history = []
        self.verification_result = None
    
    def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a verification tool"""
        print(f"  🔧 Executing: {tool_name}")
        
        try:
            if tool_name == "load_task":
                result = self.verifier.load_task()
            elif tool_name == "load_rubric":
                result = self.verifier.load_rubric()
            elif tool_name == "check_task_completeness":
                result = self.verifier.check_task_completeness()
            elif tool_name == "check_rubric_quality":
                result = self.verifier.check_rubric_quality()
            elif tool_name == "simulate_workbook_creation":
                result = self.verifier.simulate_workbook_creation()
            elif tool_name == "check_task_rubric_alignment":
                result = self.verifier.check_task_rubric_alignment()
            elif tool_name == "get_full_task_details":
                result = self.verifier.get_full_task_details()
            elif tool_name == "get_full_rubric_details":
                result = self.verifier.get_full_rubric_details()
            elif tool_name == "generate_summary_report":
                result = self.verifier.generate_summary_report()
            elif tool_name == "submit_verification_result":
                self.verification_result = arguments
                result = {"status": "success", "message": "Verification result submitted"}
            else:
                result = {"error": f"Unknown tool: {tool_name}"}
            
            result_str = json.dumps(result, indent=2, default=str)
            # Truncate long results for display
            display_result = result_str[:500] + "..." if len(result_str) > 500 else result_str
            print(f"     ✅ Result: {display_result}")
            return result_str
            
        except Exception as e:
            print(f"     ❌ Error: {e}")
            return json.dumps({"error": str(e)})
    
    def run(self) -> Dict[str, Any]:
        """Run the verification agent using GPT-5 with iterative tool calling"""
        print(f"\n{'='*70}")
        print(f"🔍 VERIFIER AGENT (GPT-5) - Starting Verification")
        print(f"📄 Task: {self.verifier.task_path}")
        print(f"📋 Rubric: {self.verifier.rubric_path}")
        print(f"{'='*70}\n")
        
        system_prompt = """You are GPT-5, the SOLE JUDGE for evaluating Excel financial modeling tasks and rubrics.

YOU ARE THE ONLY EVALUATOR - there is no code-based scoring. All quality judgments are made by YOU.

Your job is to gather information using the verification tools, then make YOUR OWN judgment about task and rubric quality.

VERIFICATION PROCESS:
1. First, load_task and load_rubric to get the basic information
2. Run check_task_completeness to get raw task data for YOUR review
3. Run check_rubric_quality to get raw rubric data for YOUR review
4. Run simulate_workbook_creation to see task clarity data
5. Run check_task_rubric_alignment to see how well they match
6. Optionally get_full_task_details and get_full_rubric_details for complete data
7. Finally, submit_verification_result with YOUR verdict

CRITICAL: YOU ARE THE JUDGE
- The tools provide RAW DATA only - they do NOT provide scores or pass/fail
- YOU must analyze the data and decide if quality is acceptable
- YOU determine the task_score (0-100) based on task clarity and completeness
- YOU determine the rubric_score (0-100) based on rubric specificity and checkability
- YOU make the final verdict: PASS (>=75 avg), PASS_WITH_WARNINGS, NEEDS_IMPROVEMENT (<60), or FAIL

QUALITY STANDARDS TO APPLY:
- Task is GOOD if a student can build the workbook from scratch without seeing the original
- Rubric is GOOD if criteria are specific enough to automatically grade (sheet names, cell references, expected values)
- Minor issues (some missing examples) = warnings, not failures
- Major issues (missing sheets, vague criteria, no cell references) = needs improvement

Be fair and practical in your evaluation. Real-world tasks don't need to be perfect."""

        user_prompt = """Please verify this task and rubric pair thoroughly.

Analyze:
1. Is the task description complete enough for a student to create the Excel workbook from scratch without any additional information?
2. Are ALL rubric criteria specific and automatically checkable (cell references, expected values, formula checks)?
3. Does the rubric properly cover all task requirements and sheets?
4. Can a student reasonably create AND can we automatically grade the final workbook?

Use the verification tools iteratively to gather evidence, then provide a detailed verdict with specific recommendations."""

        self.conversation_history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        max_iterations = 20
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n🔄 GPT-5 Iteration {iteration}")
            
            try:
                # Build request for GPT-5 reasoning model
                request = {
                    "messages": self.conversation_history,
                    "tools": VERIFIER_TOOLS,
                    "tool_choice": "auto",
                    "max_completion_tokens": 16000  # GPT-5 uses max_completion_tokens instead of max_tokens
                }
                
                # Use GPT-5 reasoning model with chat endpoint (reasoning endpoint returns 404)
                response = self.client.send_request(
                    model_name="dev-gpt-5-reasoning",
                    request=request,
                    endpoint="chat"
                )
                
                if not response or 'choices' not in response:
                    # Check for rate limit in response
                    if response and response.get('error'):
                        error_msg = str(response.get('error', '')).lower()
                        if 'rate' in error_msg or '429' in error_msg or 'limit' in error_msg:
                            print(f"⏳ Rate limited. Waiting {RATE_LIMIT_WAIT_SECONDS} seconds...")
                            time.sleep(RATE_LIMIT_WAIT_SECONDS)
                            continue
                    print(f"❌ Invalid response from GPT-5")
                    break
                
                choice = response['choices'][0]
                message = choice['message']
                finish_reason = choice.get('finish_reason', '')
                
                # Check for chain-of-thought reasoning summary (GPT-5 feature)
                if 'cot_summary' in message and message['cot_summary']:
                    cot = message['cot_summary']
                    cot_clean = cot.replace('<|im_sep|>', '\n').strip()
                    if cot_clean:
                        print(f"💭 GPT-5 Reasoning: {cot_clean[:300]}...")
                
                # Handle tool calls
                if message.get('tool_calls'):
                    tool_calls = message['tool_calls']
                    print(f"📞 GPT-5 requesting {len(tool_calls)} tool(s)")
                    
                    # Add assistant message to history
                    self.conversation_history.append({
                        "role": "assistant",
                        "content": message.get('content'),
                        "tool_calls": tool_calls
                    })
                    
                    # Execute each tool call
                    for tool_call in tool_calls:
                        tool_name = tool_call['function']['name']
                        try:
                            arguments = json.loads(tool_call['function']['arguments']) if tool_call['function']['arguments'] else {}
                        except json.JSONDecodeError as e:
                            print(f"  ⚠️ JSON parse error for {tool_name}: {e}")
                            arguments = {}
                        
                        result = self.execute_tool(tool_name, arguments)
                        
                        # Add tool result to conversation
                        self.conversation_history.append({
                            "role": "tool",
                            "tool_call_id": tool_call['id'],
                            "content": result
                        })
                        
                        # Check if final result submitted
                        if tool_name == "submit_verification_result" and self.verification_result:
                            print(f"\n✅ Verification complete!")
                            return self.format_output()
                
                # Handle text response (no tool calls)
                elif message.get('content'):
                    print(f"💬 GPT-5: {message['content'][:300]}...")
                    self.conversation_history.append({
                        "role": "assistant",
                        "content": message['content']
                    })
                    
                    # If model stopped, we're done
                    if finish_reason == 'stop':
                        break
                else:
                    print(f"⚠️ Empty response from GPT-5")
                    break
                    
            except Exception as e:
                error_str = str(e).lower()
                if 'rate' in error_str or '429' in error_str or 'limit' in error_str or 'too many' in error_str:
                    print(f"⏳ Rate limit error: {e}")
                    print(f"   Waiting {RATE_LIMIT_WAIT_SECONDS} seconds...")
                    time.sleep(RATE_LIMIT_WAIT_SECONDS)
                    continue
                print(f"❌ Error in iteration {iteration}: {e}")
                import traceback
                traceback.print_exc()
                break
        
        # Return result if available
        if self.verification_result:
            return self.format_output()
        return {"error": "Verification did not complete"}
    
    def format_output(self) -> Dict[str, Any]:
        """Format the verification output"""
        return {
            "status": "completed",
            "task_file": str(self.verifier.task_path),
            "rubric_file": str(self.verifier.rubric_path),
            "verification": self.verification_result,
            "verified_at": datetime.now().isoformat()
        }


# ============================================================================
# FILE ORGANIZATION HELPERS
# ============================================================================

def move_verified_files(task_path: str, verdict: str, output_dir: Path) -> Optional[str]:
    """Move verified task and related files to appropriate subfolder.
    
    Args:
        task_path: Path to the task JSON file
        verdict: Verification verdict (PASS, PASS_WITH_WARNINGS, etc.)
        output_dir: Directory containing the files
        
    Returns:
        Path to the verified folder if files were moved, None otherwise
    """
    # Only move files that passed verification
    if verdict not in ['PASS', 'PASS_WITH_WARNINGS']:
        return None
    
    # Create verified subfolder
    verified_dir = output_dir / "verified"
    verified_dir.mkdir(exist_ok=True)
    
    # Get the base name (e.g., "cashgap" from "task_cashgap.json")
    task_name = Path(task_path).stem.replace('task_', '')
    
    # Files to move: task, rubric, assignment, verification
    files_to_move = [
        f"task_{task_name}.json",
        f"rubric_{task_name}.json",
        f"assignment_{task_name}.txt",
        f"verification_{task_name}.json",
        f"verification_{task_name}_REPORT.txt"
    ]
    
    moved_files = []
    for filename in files_to_move:
        src = output_dir / filename
        dst = verified_dir / filename
        if src.exists():
            try:
                shutil.move(str(src), str(dst))
                moved_files.append(filename)
            except Exception as e:
                print(f"  ⚠️ Could not move {filename}: {e}")
    
    if moved_files:
        print(f"  📦 Moved {len(moved_files)} files to {verified_dir}")
        return str(verified_dir)
    
    return None


# ============================================================================
# REPORT GENERATION
# ============================================================================

def generate_verification_report(result: Dict[str, Any]) -> str:
    """Generate a human-readable verification report"""
    lines = []
    
    lines.append("=" * 80)
    lines.append("TASK & RUBRIC VERIFICATION REPORT")
    lines.append("=" * 80)
    lines.append("")
    
    v = result.get('verification', {})
    
    # Verdict
    verdict = v.get('overall_verdict', 'UNKNOWN')
    verdict_emoji = {
        'PASS': '✅',
        'PASS_WITH_WARNINGS': '⚠️',
        'NEEDS_IMPROVEMENT': '🔧',
        'FAIL': '❌'
    }.get(verdict, '❓')
    
    lines.append(f"VERDICT: {verdict_emoji} {verdict}")
    lines.append("")
    
    # Scores
    lines.append("-" * 40)
    lines.append("SCORES")
    lines.append("-" * 40)
    lines.append(f"  Task Quality:   {v.get('task_score', 'N/A')}/100")
    lines.append(f"  Rubric Quality: {v.get('rubric_score', 'N/A')}/100")
    lines.append("")
    
    # Feasibility
    lines.append("-" * 40)
    lines.append("FEASIBILITY")
    lines.append("-" * 40)
    can_complete = v.get('can_student_complete', False)
    can_grade = v.get('can_auto_grade', False)
    lines.append(f"  Student can complete task: {'✅ Yes' if can_complete else '❌ No'}")
    lines.append(f"  Can be auto-graded:        {'✅ Yes' if can_grade else '❌ No'}")
    lines.append("")
    
    # Summary
    lines.append("-" * 40)
    lines.append("SUMMARY")
    lines.append("-" * 40)
    lines.append(v.get('summary', 'No summary provided'))
    lines.append("")
    
    # Issues
    issues = v.get('key_issues', [])
    if issues:
        lines.append("-" * 40)
        lines.append("KEY ISSUES")
        lines.append("-" * 40)
        for issue in issues:
            lines.append(f"  ❌ {issue}")
        lines.append("")
    
    # Recommendations
    recs = v.get('recommendations', [])
    if recs:
        lines.append("-" * 40)
        lines.append("RECOMMENDATIONS")
        lines.append("-" * 40)
        for rec in recs:
            lines.append(f"  💡 {rec}")
        lines.append("")
    
    lines.append("=" * 80)
    lines.append(f"Verified: {result.get('verified_at', 'Unknown')}")
    lines.append("=" * 80)
    
    return "\n".join(lines)


# ============================================================================
# MAIN
# ============================================================================

def process_single_verification(task_path: str, rubric_path: str = None, move_verified: bool = False) -> Dict[str, Any]:
    """Process a single task/rubric verification
    
    Args:
        task_path: Path to the task JSON file
        rubric_path: Optional path to rubric JSON file
        move_verified: If True, move verified files to 'verified' subfolder
    """
    print(f"\n{'#'*70}")
    print(f"# Verifying: {os.path.basename(task_path)}")
    print(f"{'#'*70}")
    
    try:
        agent = VerifierAgent(task_path, rubric_path)
        result = agent.run()
        
        if result.get('status') == 'completed':
            # Save verification result
            output_dir = Path(task_path).parent
            task_name = Path(task_path).stem.replace('task_', '')
            
            result_file = output_dir / f"verification_{task_name}.json"
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\n💾 Verification saved: {result_file}")
            
            # Generate and save report
            report = generate_verification_report(result)
            report_file = output_dir / f"verification_{task_name}_REPORT.txt"
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"📄 Report saved: {report_file}")
            
            # Print summary
            v = result.get('verification', {})
            verdict = v.get('overall_verdict', 'UNKNOWN')
            print(f"\n📊 VERDICT: {verdict}")
            print(f"   Task Score: {v.get('task_score', 'N/A')}/100")
            print(f"   Rubric Score: {v.get('rubric_score', 'N/A')}/100")
            
            # Move verified files if requested
            if move_verified:
                moved_to = move_verified_files(task_path, verdict, output_dir)
                if moved_to:
                    result['moved_to'] = moved_to
            
            return result
        else:
            print(f"❌ Verification failed: {result.get('error', 'Unknown')}")
            return result
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python verifier_agent.py <task_json>              # Verify single task")
        print("  python verifier_agent.py <task_json> <rubric_json> # Verify with specific rubric")
        print("  python verifier_agent.py --batch <output_dir>     # Verify all in directory")
        print("  python verifier_agent.py --batch <output_dir> --move  # Verify and move passed to 'verified' folder")
        print("  python verifier_agent.py --move-verified <output_dir> # Move already verified (PASS) tasks to 'verified' folder")
        print("\nExamples:")
        print("  python verifier_agent.py output/task_Box_IPO.json")
        print("  python verifier_agent.py --batch output/")
        print("  python verifier_agent.py --batch output/ --move")
        print("  python verifier_agent.py --move-verified output/")
        sys.exit(1)
    
    # Handle --move-verified command (move already verified tasks without re-running verification)
    if sys.argv[1] == "--move-verified":
        if len(sys.argv) < 3:
            print("❌ Please specify output directory")
            sys.exit(1)
        
        output_dir = Path(sys.argv[2])
        if not output_dir.is_dir():
            print(f"❌ Not a directory: {output_dir}")
            sys.exit(1)
        
        print(f"📦 Moving Verified Tasks")
        print(f"📁 Directory: {output_dir}")
        
        # Find all verification files
        verification_files = list(output_dir.glob("verification_*.json"))
        # Exclude _REPORT.txt files
        verification_files = [f for f in verification_files if not f.name.endswith('_REPORT.txt')]
        
        print(f"📊 Found {len(verification_files)} verification files")
        
        moved_count = 0
        for vf in verification_files:
            try:
                with open(vf, 'r', encoding='utf-8') as f:
                    result = json.load(f)
                
                verdict = result.get('verification', {}).get('overall_verdict', 'UNKNOWN')
                task_name = vf.stem.replace('verification_', '')
                task_path = output_dir / f"task_{task_name}.json"
                
                if task_path.exists():
                    moved_to = move_verified_files(str(task_path), verdict, output_dir)
                    if moved_to:
                        moved_count += 1
                        print(f"  ✅ Moved: {task_name} ({verdict})")
                    else:
                        print(f"  ⏭️  Skipped: {task_name} ({verdict})")
                        
            except Exception as e:
                print(f"  ❌ Error processing {vf.name}: {e}")
        
        print(f"\n{'='*70}")
        print(f"📊 MOVE COMPLETE")
        print(f"{'='*70}")
        print(f"📦 Moved: {moved_count} task sets to 'verified' folder")
        sys.exit(0)
    
    if sys.argv[1] == "--batch":
        if len(sys.argv) < 3:
            print("❌ Please specify output directory")
            sys.exit(1)
        
        output_dir = Path(sys.argv[2])
        if not output_dir.is_dir():
            print(f"❌ Not a directory: {output_dir}")
            sys.exit(1)
        
        # Check for --move flag
        move_verified = "--move" in sys.argv
        
        print(f"🚀 Batch Verification Mode")
        print(f"📁 Directory: {output_dir}")
        if move_verified:
            print(f"📦 Will move verified tasks to 'verified' subfolder")
        
        # Find all task files
        task_files = list(output_dir.glob("task_*.json"))
        print(f"📊 Found {len(task_files)} task files")
        
        results = {"pass": 0, "warn": 0, "fail": 0, "moved": 0}
        
        for i, task_file in enumerate(task_files, 1):
            print(f"\n[{i}/{len(task_files)}] {task_file.name}")
            result = process_single_verification(str(task_file), move_verified=move_verified)
            
            verdict = result.get('verification', {}).get('overall_verdict', 'UNKNOWN')
            if verdict == 'PASS':
                results['pass'] += 1
            elif verdict in ['PASS_WITH_WARNINGS', 'NEEDS_IMPROVEMENT']:
                results['warn'] += 1
            else:
                results['fail'] += 1
            
            if result.get('moved_to'):
                results['moved'] += 1
        
        print(f"\n{'='*70}")
        print(f"📊 BATCH VERIFICATION COMPLETE")
        print(f"{'='*70}")
        print(f"✅ Passed: {results['pass']}")
        print(f"⚠️  Warnings: {results['warn']}")
        print(f"❌ Failed: {results['fail']}")
        if move_verified:
            print(f"📦 Moved: {results['moved']} task sets to 'verified' folder")
        
    else:
        task_path = sys.argv[1]
        rubric_path = sys.argv[2] if len(sys.argv) > 2 else None
        
        if not os.path.isabs(task_path):
            task_path = os.path.abspath(task_path)
        if rubric_path and not os.path.isabs(rubric_path):
            rubric_path = os.path.abspath(rubric_path)
        
        print(f"🚀 Starting Verifier Agent")
        process_single_verification(task_path, rubric_path)


if __name__ == "__main__":
    main()
