"""
Improvement Agent - Iterative Task/Rubric Improvement Loop

This agent orchestrates the feedback loop between:
1. Task Generator (creates initial task + rubric from xlsx)
2. Verifier Agent (evaluates task + rubric quality)
3. Improver Agent (uses GPT-5 to improve based on feedback)

The loop continues until the task passes verification or max iterations reached.
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from substrate import LLMClient

# Rate limit settings
RATE_LIMIT_WAIT_SECONDS = 60
MAX_IMPROVEMENT_ITERATIONS = 6
MAX_IMPROVER_TOOL_CALLS = 60  # Allow more tool calls for comprehensive improvements

# Improvement tools for GPT-5
IMPROVEMENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "load_current_task",
            "description": "Load the current task JSON that needs improvement",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "load_current_rubric",
            "description": "Load the current rubric JSON that needs improvement",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "load_verification_feedback",
            "description": "Load the verification feedback from the verifier agent",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_task_title",
            "description": "Update the task title to be more descriptive",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_title": {
                        "type": "string",
                        "description": "The new, improved task title"
                    }
                },
                "required": ["new_title"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_task_description",
            "description": "Update the overall task description to provide more context",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_description": {
                        "type": "string",
                        "description": "The new, improved task description with more detail"
                    }
                },
                "required": ["new_description"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_sheet_description",
            "description": "Update a specific sheet's description to provide more detail",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the sheet to update"
                    },
                    "new_description": {
                        "type": "string",
                        "description": "The new, improved sheet description"
                    }
                },
                "required": ["sheet_name", "new_description"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_field_to_sheet",
            "description": "Add a new required field to a sheet specification",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the sheet"
                    },
                    "field_name": {
                        "type": "string",
                        "description": "Name of the field to add"
                    },
                    "field_type": {
                        "type": "string",
                        "enum": ["text", "number", "currency", "percentage", "date", "formula"],
                        "description": "Type of the field"
                    },
                    "example_value": {
                        "type": "string",
                        "description": "Example value for this field"
                    },
                    "cell_reference": {
                        "type": "string",
                        "description": "Optional cell reference (e.g., 'A1', 'B5')"
                    }
                },
                "required": ["sheet_name", "field_name", "field_type"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_field_details",
            "description": "Update details of an existing field in a sheet",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the sheet"
                    },
                    "field_name": {
                        "type": "string",
                        "description": "Name of the field to update"
                    },
                    "new_example_value": {
                        "type": "string",
                        "description": "New example value"
                    },
                    "new_cell_reference": {
                        "type": "string",
                        "description": "New cell reference"
                    },
                    "formula_hint": {
                        "type": "string",
                        "description": "Hint about the formula to use (e.g., '=SUM(B2:B10)')"
                    }
                },
                "required": ["sheet_name", "field_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_rubric_criterion",
            "description": "Add a new criterion to the rubric",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["Structure", "Data", "Formulas", "Formatting", "Links"],
                        "description": "Category of the criterion"
                    },
                    "criterion": {
                        "type": "string",
                        "description": "Description of what to check"
                    },
                    "check_type": {
                        "type": "string",
                        "enum": ["exists", "value", "formula", "range", "format", "link"],
                        "description": "Type of check to perform"
                    },
                    "sheet_name": {
                        "type": "string",
                        "description": "Sheet where this check applies"
                    },
                    "cell_reference": {
                        "type": "string",
                        "description": "Cell reference for the check"
                    },
                    "expected_value": {
                        "type": "string",
                        "description": "Expected value or formula pattern"
                    },
                    "points": {
                        "type": "integer",
                        "description": "Points for this criterion"
                    }
                },
                "required": ["category", "criterion", "check_type", "sheet_name", "points"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_rubric_criterion",
            "description": "Update an existing rubric criterion to be more specific",
            "parameters": {
                "type": "object",
                "properties": {
                    "criterion_index": {
                        "type": "integer",
                        "description": "Index of the criterion to update (0-based)"
                    },
                    "new_criterion": {
                        "type": "string",
                        "description": "New criterion description"
                    },
                    "new_check_type": {
                        "type": "string",
                        "enum": ["exists", "value", "formula", "range", "format", "link"],
                        "description": "New check type"
                    },
                    "new_cell_reference": {
                        "type": "string",
                        "description": "New cell reference"
                    },
                    "new_expected_value": {
                        "type": "string",
                        "description": "New expected value"
                    }
                },
                "required": ["criterion_index"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remove_vague_criterion",
            "description": "Remove a vague or uncheckable criterion from the rubric",
            "parameters": {
                "type": "object",
                "properties": {
                    "criterion_index": {
                        "type": "integer",
                        "description": "Index of the criterion to remove (0-based)"
                    }
                },
                "required": ["criterion_index"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_formula_specification",
            "description": "Add a detailed formula specification for a cell",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the sheet"
                    },
                    "cell_reference": {
                        "type": "string",
                        "description": "Cell reference (e.g., 'C5')"
                    },
                    "formula_pattern": {
                        "type": "string",
                        "description": "The formula pattern (e.g., '=B5*C5' or '=SUM(A1:A10)')"
                    },
                    "description": {
                        "type": "string",
                        "description": "What this formula calculates"
                    }
                },
                "required": ["sheet_name", "cell_reference", "formula_pattern", "description"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "submit_improvements",
            "description": "Submit all improvements made to the task and rubric",
            "parameters": {
                "type": "object",
                "properties": {
                    "improvement_summary": {
                        "type": "string",
                        "description": "Summary of all improvements made"
                    },
                    "confidence_score": {
                        "type": "integer",
                        "description": "Confidence that improvements address the feedback (0-100)"
                    }
                },
                "required": ["improvement_summary", "confidence_score"]
            }
        }
    }
]


class TaskImprover:
    """Manages task and rubric improvements based on verification feedback"""
    
    def __init__(self, task_path: str, rubric_path: str, verification_result: Dict[str, Any]):
        self.task_path = task_path
        self.rubric_path = rubric_path
        self.verification_result = verification_result
        
        # Load current task and rubric
        self.task = self._load_json(task_path)
        self.rubric = self._load_json(rubric_path)
        
        # Track improvements
        self.improvements_made = []
        self.improvement_result = None
    
    def _load_json(self, path: str) -> Dict[str, Any]:
        """Load JSON file"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            return {"error": str(e)}
    
    def _save_json(self, path: str, data: Dict[str, Any]):
        """Save JSON file"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def get_task(self) -> Dict[str, Any]:
        """Get current task"""
        return self.task
    
    def get_rubric(self) -> Dict[str, Any]:
        """Get current rubric"""
        return self.rubric
    
    def get_feedback(self) -> Dict[str, Any]:
        """Get verification feedback in a structured format"""
        v = self.verification_result.get('verification', {})
        return {
            "overall_verdict": v.get('overall_verdict', 'UNKNOWN'),
            "task_score": v.get('task_score', 0),
            "rubric_score": v.get('rubric_score', 0),
            "task_issues": v.get('task_issues', []),
            "rubric_issues": v.get('rubric_issues', []),
            "recommendations": v.get('recommendations', []),
            "detailed_feedback": v.get('detailed_feedback', '')
        }
    
    def update_task_title(self, new_title: str) -> Dict[str, Any]:
        """Update task title"""
        old_title = self.task.get('title', '')
        self.task['title'] = new_title
        self.improvements_made.append(f"Updated title: '{old_title}' -> '{new_title}'")
        return {"status": "success", "old_title": old_title, "new_title": new_title}
    
    def update_task_description(self, new_description: str) -> Dict[str, Any]:
        """Update task description"""
        self.task['description'] = new_description
        self.improvements_made.append(f"Updated task description")
        return {"status": "success", "description_updated": True}
    
    def update_sheet_description(self, sheet_name: str, new_description: str) -> Dict[str, Any]:
        """Update a sheet's description"""
        for sheet in self.task.get('sheets_to_create', []):
            if sheet.get('name') == sheet_name:
                sheet['description'] = new_description
                self.improvements_made.append(f"Updated description for sheet '{sheet_name}'")
                return {"status": "success", "sheet": sheet_name}
        return {"status": "error", "message": f"Sheet '{sheet_name}' not found"}
    
    def add_field_to_sheet(self, sheet_name: str, field_name: str, field_type: str,
                          example_value: str = None, cell_reference: str = None) -> Dict[str, Any]:
        """Add a field to a sheet"""
        for sheet in self.task.get('sheets_to_create', []):
            if sheet.get('name') == sheet_name:
                if 'required_fields' not in sheet:
                    sheet['required_fields'] = []
                
                new_field = {
                    "field_name": field_name,
                    "field_type": field_type
                }
                if example_value:
                    new_field["example_value"] = example_value
                if cell_reference:
                    new_field["cell_reference"] = cell_reference
                
                sheet['required_fields'].append(new_field)
                self.improvements_made.append(f"Added field '{field_name}' to sheet '{sheet_name}'")
                return {"status": "success", "field": new_field}
        return {"status": "error", "message": f"Sheet '{sheet_name}' not found"}
    
    def update_field_details(self, sheet_name: str, field_name: str,
                            new_example_value: str = None, new_cell_reference: str = None,
                            formula_hint: str = None) -> Dict[str, Any]:
        """Update field details"""
        for sheet in self.task.get('sheets_to_create', []):
            if sheet.get('name') == sheet_name:
                for field in sheet.get('required_fields', []):
                    if field.get('field_name') == field_name:
                        if new_example_value:
                            field['example_value'] = new_example_value
                        if new_cell_reference:
                            field['cell_reference'] = new_cell_reference
                        if formula_hint:
                            field['formula_hint'] = formula_hint
                        self.improvements_made.append(f"Updated field '{field_name}' in sheet '{sheet_name}'")
                        return {"status": "success", "field": field}
                return {"status": "error", "message": f"Field '{field_name}' not found in sheet '{sheet_name}'"}
        return {"status": "error", "message": f"Sheet '{sheet_name}' not found"}
    
    def add_rubric_criterion(self, category: str, criterion: str, check_type: str,
                            sheet_name: str, points: int, cell_reference: str = None,
                            expected_value: str = None) -> Dict[str, Any]:
        """Add a rubric criterion"""
        new_criterion = {
            "category": category,
            "criterion": criterion,
            "check_type": check_type,
            "sheet_name": sheet_name,
            "points": points
        }
        if cell_reference:
            new_criterion["cell_reference"] = cell_reference
        if expected_value:
            new_criterion["expected_value"] = expected_value
        
        self.rubric['criteria'].append(new_criterion)
        self.rubric['total_points'] = self.rubric.get('total_points', 0) + points
        self.improvements_made.append(f"Added rubric criterion: '{criterion}'")
        return {"status": "success", "criterion": new_criterion}
    
    def update_rubric_criterion(self, criterion_index: int, new_criterion: str = None,
                               new_check_type: str = None, new_cell_reference: str = None,
                               new_expected_value: str = None) -> Dict[str, Any]:
        """Update a rubric criterion"""
        if criterion_index < 0 or criterion_index >= len(self.rubric.get('criteria', [])):
            return {"status": "error", "message": f"Invalid criterion index: {criterion_index}"}
        
        crit = self.rubric['criteria'][criterion_index]
        old_criterion = crit.get('criterion', '')
        
        if new_criterion:
            crit['criterion'] = new_criterion
        if new_check_type:
            crit['check_type'] = new_check_type
        if new_cell_reference:
            crit['cell_reference'] = new_cell_reference
        if new_expected_value:
            crit['expected_value'] = new_expected_value
        
        self.improvements_made.append(f"Updated criterion #{criterion_index}: '{old_criterion[:50]}...'")
        return {"status": "success", "updated_criterion": crit}
    
    def remove_vague_criterion(self, criterion_index: int) -> Dict[str, Any]:
        """Remove a vague criterion"""
        if criterion_index < 0 or criterion_index >= len(self.rubric.get('criteria', [])):
            return {"status": "error", "message": f"Invalid criterion index: {criterion_index}"}
        
        removed = self.rubric['criteria'].pop(criterion_index)
        self.rubric['total_points'] = self.rubric.get('total_points', 0) - removed.get('points', 0)
        self.improvements_made.append(f"Removed vague criterion: '{removed.get('criterion', '')[:50]}...'")
        return {"status": "success", "removed": removed}
    
    def add_formula_specification(self, sheet_name: str, cell_reference: str,
                                  formula_pattern: str, description: str) -> Dict[str, Any]:
        """Add formula specification to task"""
        for sheet in self.task.get('sheets_to_create', []):
            if sheet.get('name') == sheet_name:
                if 'formula_specifications' not in sheet:
                    sheet['formula_specifications'] = []
                
                spec = {
                    "cell": cell_reference,
                    "formula": formula_pattern,
                    "description": description
                }
                sheet['formula_specifications'].append(spec)
                self.improvements_made.append(f"Added formula spec for {sheet_name}!{cell_reference}")
                return {"status": "success", "spec": spec}
        return {"status": "error", "message": f"Sheet '{sheet_name}' not found"}
    
    def submit_improvements(self, improvement_summary: str, confidence_score: int) -> Dict[str, Any]:
        """Submit all improvements"""
        self.improvement_result = {
            "summary": improvement_summary,
            "confidence": confidence_score,
            "improvements_count": len(self.improvements_made),
            "improvements": self.improvements_made
        }
        return {"status": "success", "result": self.improvement_result}
    
    def save_improved_files(self):
        """Save improved task and rubric"""
        # Save with _improved suffix first time, then overwrite
        self._save_json(self.task_path, self.task)
        self._save_json(self.rubric_path, self.rubric)
        return True


class ImprovementAgent:
    """GPT-5 agent that improves tasks based on verification feedback"""
    
    def __init__(self, task_path: str, rubric_path: str, verification_result: Dict[str, Any]):
        self.improver = TaskImprover(task_path, rubric_path, verification_result)
        self.client = LLMClient(use_dev_capacity=True)
        self.conversation_history = []
        self.improvement_complete = False
    
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute a tool and return result"""
        result = {}
        
        try:
            if tool_name == "load_current_task":
                result = self.improver.get_task()
            elif tool_name == "load_current_rubric":
                result = self.improver.get_rubric()
            elif tool_name == "load_verification_feedback":
                result = self.improver.get_feedback()
            elif tool_name == "update_task_title":
                result = self.improver.update_task_title(arguments.get('new_title', ''))
            elif tool_name == "update_task_description":
                result = self.improver.update_task_description(arguments.get('new_description', ''))
            elif tool_name == "update_sheet_description":
                result = self.improver.update_sheet_description(
                    arguments.get('sheet_name', ''),
                    arguments.get('new_description', '')
                )
            elif tool_name == "add_field_to_sheet":
                result = self.improver.add_field_to_sheet(
                    arguments.get('sheet_name', ''),
                    arguments.get('field_name', ''),
                    arguments.get('field_type', 'text'),
                    arguments.get('example_value'),
                    arguments.get('cell_reference')
                )
            elif tool_name == "update_field_details":
                result = self.improver.update_field_details(
                    arguments.get('sheet_name', ''),
                    arguments.get('field_name', ''),
                    arguments.get('new_example_value'),
                    arguments.get('new_cell_reference'),
                    arguments.get('formula_hint')
                )
            elif tool_name == "add_rubric_criterion":
                result = self.improver.add_rubric_criterion(
                    arguments.get('category', 'Data'),
                    arguments.get('criterion', ''),
                    arguments.get('check_type', 'value'),
                    arguments.get('sheet_name', ''),
                    arguments.get('points', 1),
                    arguments.get('cell_reference'),
                    arguments.get('expected_value')
                )
            elif tool_name == "update_rubric_criterion":
                result = self.improver.update_rubric_criterion(
                    arguments.get('criterion_index', 0),
                    arguments.get('new_criterion'),
                    arguments.get('new_check_type'),
                    arguments.get('new_cell_reference'),
                    arguments.get('new_expected_value')
                )
            elif tool_name == "remove_vague_criterion":
                result = self.improver.remove_vague_criterion(arguments.get('criterion_index', 0))
            elif tool_name == "add_formula_specification":
                result = self.improver.add_formula_specification(
                    arguments.get('sheet_name', ''),
                    arguments.get('cell_reference', ''),
                    arguments.get('formula_pattern', ''),
                    arguments.get('description', '')
                )
            elif tool_name == "submit_improvements":
                result = self.improver.submit_improvements(
                    arguments.get('improvement_summary', ''),
                    arguments.get('confidence_score', 50)
                )
                self.improvement_complete = True
            else:
                result = {"error": f"Unknown tool: {tool_name}"}
        except Exception as e:
            result = {"error": str(e)}
        
        result_str = json.dumps(result, indent=2, default=str)
        print(f"  🔧 Executing: {tool_name}")
        print(f"     ✅ Result: {result_str[:200]}{'...' if len(result_str) > 200 else ''}")
        return result_str
    
    def run(self) -> Dict[str, Any]:
        """Run the improvement agent"""
        print(f"\n{'='*70}")
        print(f"🔧 IMPROVEMENT AGENT (GPT-5) - Improving Task/Rubric")
        print(f"📄 Task: {self.improver.task_path}")
        print(f"📋 Rubric: {self.improver.rubric_path}")
        print(f"{'='*70}\n")
        
        feedback = self.improver.get_feedback()
        print(f"📊 Current Status: {feedback['overall_verdict']}")
        print(f"   Task Score: {feedback['task_score']}/100")
        print(f"   Rubric Score: {feedback['rubric_score']}/100")
        
        system_prompt = """You are an expert at improving Excel financial modeling task specifications and rubrics.

You have received verification feedback indicating issues with a task and/or rubric. Your job is to:
1. Load the current task, rubric, and verification feedback
2. Analyze the specific issues identified
3. Make targeted improvements to address each issue
4. Submit your improvements with a summary

COMMON ISSUES TO FIX:
- Vague task descriptions -> Add specific details, cell references, example values
- Missing formula specifications -> Add formula patterns (e.g., '=SUM(A1:A10)')
- Uncheckable rubric criteria -> Make criteria specific with cell references and expected values
- Unnamed columns in rubric -> Replace with specific column names or remove
- Missing sheet coverage -> Add criteria for uncovered sheets

IMPROVEMENT STRATEGY:
1. First load all three: task, rubric, and feedback
2. For each task issue, use update tools to fix
3. For each rubric issue, update or remove vague criteria
4. Add any missing specifications
5. Submit with summary of changes

Be specific and actionable. Every improvement should make the task more completable and the rubric more checkable."""

        user_prompt = f"""The verifier found issues with this task/rubric pair:

VERDICT: {feedback['overall_verdict']}
TASK SCORE: {feedback['task_score']}/100
RUBRIC SCORE: {feedback['rubric_score']}/100

TASK ISSUES:
{json.dumps(feedback['task_issues'], indent=2)}

RUBRIC ISSUES:
{json.dumps(feedback['rubric_issues'], indent=2)}

RECOMMENDATIONS:
{json.dumps(feedback['recommendations'], indent=2)}

Please load the task and rubric, analyze the issues, and make improvements to address the feedback. Focus on making the task self-contained and the rubric automatically checkable."""

        self.conversation_history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        max_iterations = MAX_IMPROVER_TOOL_CALLS
        iteration = 0
        
        while iteration < max_iterations and not self.improvement_complete:
            iteration += 1
            print(f"\n🔄 Improvement Iteration {iteration}")
            
            # If we're near the iteration limit, force submission
            if iteration >= max_iterations - 2 and not self.improvement_complete:
                print(f"⚠️ Approaching iteration limit, requesting submission...")
                self.conversation_history.append({
                    "role": "user",
                    "content": "You are running out of iterations. Please call submit_improvements now with a summary of all changes made so far."
                })
            
            try:
                request = {
                    "messages": self.conversation_history,
                    "tools": IMPROVEMENT_TOOLS,
                    "tool_choice": "auto",
                    "max_completion_tokens": 16000
                }
                
                response = self.client.send_request(
                    model_name="dev-gpt-5-reasoning",
                    request=request,
                    endpoint="chat"
                )
                
                if not response or 'choices' not in response:
                    print(f"❌ Invalid response from GPT-5")
                    break
                
                choice = response['choices'][0]
                message = choice['message']
                finish_reason = choice.get('finish_reason', '')
                
                # Show reasoning
                if message.get('cot_summary'):
                    cot = message['cot_summary'].replace('<|im_sep|>', '\n').strip()
                    if cot:
                        print(f"💭 GPT-5 Reasoning: {cot[:200]}...")
                
                # Handle tool calls
                if message.get('tool_calls'):
                    tool_calls = message['tool_calls']
                    print(f"📞 GPT-5 requesting {len(tool_calls)} tool(s)")
                    
                    self.conversation_history.append({
                        "role": "assistant",
                        "content": message.get('content'),
                        "tool_calls": tool_calls
                    })
                    
                    for tool_call in tool_calls:
                        tool_name = tool_call['function']['name']
                        try:
                            arguments = json.loads(tool_call['function']['arguments']) if tool_call['function']['arguments'] else {}
                        except json.JSONDecodeError:
                            arguments = {}
                        
                        result = self.execute_tool(tool_name, arguments)
                        
                        self.conversation_history.append({
                            "role": "tool",
                            "tool_call_id": tool_call['id'],
                            "content": result
                        })
                        
                        if self.improvement_complete:
                            break
                
                elif message.get('content'):
                    print(f"💬 GPT-5: {message['content'][:200]}...")
                    self.conversation_history.append({
                        "role": "assistant",
                        "content": message['content']
                    })
                    if finish_reason == 'stop':
                        break
                else:
                    break
                    
            except Exception as e:
                error_str = str(e).lower()
                if 'rate' in error_str or '429' in error_str or 'limit' in error_str:
                    print(f"⏳ Rate limited. Waiting {RATE_LIMIT_WAIT_SECONDS} seconds...")
                    time.sleep(RATE_LIMIT_WAIT_SECONDS)
                    continue
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
                break
        
        if self.improvement_complete:
            # Save improved files
            self.improver.save_improved_files()
            print(f"\n✅ Improvements saved!")
            return {
                "status": "improved",
                "result": self.improver.improvement_result,
                "task_path": self.improver.task_path,
                "rubric_path": self.improver.rubric_path
            }
        
        return {"status": "failed", "error": "Improvement did not complete"}


def run_verification(task_path: str, rubric_path: str = None) -> Dict[str, Any]:
    """Run verifier agent and return result"""
    from verifier_agent import VerifierAgent
    
    if rubric_path is None:
        # Derive rubric path from task path
        rubric_path = task_path.replace('task_', 'rubric_')
    
    agent = VerifierAgent(task_path, rubric_path)
    return agent.run()


def improvement_loop(task_path: str, rubric_path: str = None, max_iterations: int = 3) -> Dict[str, Any]:
    """
    Run the improvement loop:
    1. Verify task/rubric
    2. If issues found, improve
    3. Re-verify
    4. Repeat until pass or max iterations
    """
    if rubric_path is None:
        rubric_path = task_path.replace('task_', 'rubric_')
    
    print(f"\n{'#'*70}")
    print(f"# IMPROVEMENT LOOP")
    print(f"# Task: {os.path.basename(task_path)}")
    print(f"# Max Iterations: {max_iterations}")
    print(f"{'#'*70}")
    
    history = []
    
    for iteration in range(1, max_iterations + 1):
        print(f"\n{'='*70}")
        print(f"📍 ITERATION {iteration}/{max_iterations}")
        print(f"{'='*70}")
        
        # Step 1: Verify
        print(f"\n🔍 Step 1: Running Verification...")
        verification_result = run_verification(task_path, rubric_path)
        
        verdict = verification_result.get('verification', {}).get('overall_verdict', 'UNKNOWN')
        task_score = verification_result.get('verification', {}).get('task_score', 0)
        rubric_score = verification_result.get('verification', {}).get('rubric_score', 0)
        
        history.append({
            "iteration": iteration,
            "verdict": verdict,
            "task_score": task_score,
            "rubric_score": rubric_score
        })
        
        print(f"\n📊 Verification Result:")
        print(f"   Verdict: {verdict}")
        print(f"   Task Score: {task_score}/100")
        print(f"   Rubric Score: {rubric_score}/100")
        
        # Check if passed
        if verdict == 'PASS':
            print(f"\n✅ Task/Rubric PASSED verification!")
            return {
                "status": "success",
                "final_verdict": verdict,
                "iterations": iteration,
                "history": history,
                "task_path": task_path,
                "rubric_path": rubric_path
            }
        
        # Check if good enough (PASS_WITH_WARNINGS with high scores)
        if verdict == 'PASS_WITH_WARNINGS' and task_score >= 80 and rubric_score >= 80:
            print(f"\n✅ Task/Rubric meets quality threshold (PASS_WITH_WARNINGS, scores >= 80)")
            return {
                "status": "success",
                "final_verdict": verdict,
                "iterations": iteration,
                "history": history,
                "task_path": task_path,
                "rubric_path": rubric_path
            }
        
        # Step 2: Improve
        if iteration < max_iterations:
            print(f"\n🔧 Step 2: Running Improvement Agent...")
            improver = ImprovementAgent(task_path, rubric_path, verification_result)
            improvement_result = improver.run()
            
            if improvement_result.get('status') == 'improved':
                print(f"\n✅ Improvements applied:")
                for imp in improvement_result.get('result', {}).get('improvements', [])[:5]:
                    print(f"   - {imp}")
                if len(improvement_result.get('result', {}).get('improvements', [])) > 5:
                    print(f"   ... and {len(improvement_result['result']['improvements']) - 5} more")
            else:
                print(f"\n⚠️ Improvement failed, continuing anyway...")
        else:
            print(f"\n⚠️ Max iterations reached")
    
    return {
        "status": "max_iterations_reached",
        "final_verdict": history[-1]['verdict'] if history else 'UNKNOWN',
        "iterations": max_iterations,
        "history": history,
        "task_path": task_path,
        "rubric_path": rubric_path
    }


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python improvement_agent.py <task_json>              # Single improvement loop")
        print("  python improvement_agent.py --improve <task_json>    # Just run improver once")
        print("  python improvement_agent.py --batch <output_dir>     # Batch improvement loop")
        print("\nExamples:")
        print("  python improvement_agent.py output/task_Box_IPO.json")
        print("  python improvement_agent.py --batch output/")
        sys.exit(1)
    
    if sys.argv[1] == "--improve" and len(sys.argv) >= 3:
        # Single improvement (requires verification result)
        task_path = sys.argv[2]
        if not os.path.isabs(task_path):
            task_path = os.path.abspath(task_path)
        
        rubric_path = task_path.replace('task_', 'rubric_')
        
        # First verify
        print("🔍 Running verification first...")
        verification_result = run_verification(task_path, rubric_path)
        
        # Then improve
        improver = ImprovementAgent(task_path, rubric_path, verification_result)
        result = improver.run()
        print(f"\n📊 Result: {json.dumps(result, indent=2)}")
    
    elif sys.argv[1] == "--batch" and len(sys.argv) >= 3:
        output_dir = Path(sys.argv[2])
        if not output_dir.is_dir():
            print(f"❌ Not a directory: {output_dir}")
            sys.exit(1)
        
        task_files = list(output_dir.glob("task_*.json"))
        print(f"🚀 Batch Improvement Mode")
        print(f"📁 Directory: {output_dir}")
        print(f"📊 Found {len(task_files)} task files")
        
        results = {"pass": 0, "improved": 0, "failed": 0}
        
        for i, task_file in enumerate(task_files, 1):
            print(f"\n[{i}/{len(task_files)}] {task_file.name}")
            
            result = improvement_loop(str(task_file), max_iterations=MAX_IMPROVEMENT_ITERATIONS)
            
            if result['status'] == 'success':
                if result['iterations'] == 1:
                    results['pass'] += 1
                else:
                    results['improved'] += 1
            else:
                results['failed'] += 1
        
        print(f"\n{'='*70}")
        print(f"📊 BATCH IMPROVEMENT COMPLETE")
        print(f"{'='*70}")
        print(f"✅ Passed (no changes needed): {results['pass']}")
        print(f"🔧 Improved: {results['improved']}")
        print(f"❌ Failed to meet threshold: {results['failed']}")
    
    else:
        # Single improvement loop
        task_path = sys.argv[1]
        if not os.path.isabs(task_path):
            task_path = os.path.abspath(task_path)
        
        result = improvement_loop(task_path, max_iterations=MAX_IMPROVEMENT_ITERATIONS)
        
        print(f"\n{'='*70}")
        print(f"📊 FINAL RESULT")
        print(f"{'='*70}")
        print(f"Status: {result['status']}")
        print(f"Final Verdict: {result['final_verdict']}")
        print(f"Iterations: {result['iterations']}")
        print(f"\nHistory:")
        for h in result['history']:
            print(f"  Iteration {h['iteration']}: {h['verdict']} (Task: {h['task_score']}, Rubric: {h['rubric_score']})")


if __name__ == "__main__":
    main()
