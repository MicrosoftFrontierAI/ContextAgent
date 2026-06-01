#!/usr/bin/env python3
"""
Finance Sheet Task Agent

A GPT-5 powered agent that:
1. Takes an Excel (.xlsx) file as input
2. Uses tools to explore and analyze the file
3. Creates detailed task specifications and evaluation rubrics

Usage:
    python task_agent.py <path_to_xlsx_file>
"""

import sys
import os
import json
import time
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from substrate import LLMClient

# Rate limit retry settings
RATE_LIMIT_WAIT_SECONDS = 60
MAX_RATE_LIMIT_RETRIES = 3

# ============================================================================
# TOOL DEFINITIONS - Functions GPT-5 can call
# ============================================================================

class ExcelExplorer:
    """Tools for exploring Excel files"""
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.workbook = None
        self.sheets_data = {}
        
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not self.file_path.suffix.lower() in ['.xlsx', '.xls']:
            raise ValueError(f"Not an Excel file: {file_path}")
    
    def get_file_info(self) -> Dict[str, Any]:
        """Get basic file information"""
        stat = self.file_path.stat()
        return {
            'filename': self.file_path.name,
            'size_kb': round(stat.st_size / 1024, 2),
            'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
            'extension': self.file_path.suffix
        }
    
    def list_sheets(self) -> List[Dict[str, Any]]:
        """List all worksheets in the Excel file"""
        try:
            xl = pd.ExcelFile(self.file_path)
            sheets = []
            for sheet_name in xl.sheet_names:
                df = pd.read_excel(xl, sheet_name=sheet_name, nrows=5)
                sheets.append({
                    'name': sheet_name,
                    'columns': len(df.columns),
                    'preview_rows': len(df)
                })
            return sheets
        except Exception as e:
            return [{'error': str(e)}]
    
    def get_sheet_structure(self, sheet_name: str) -> Dict[str, Any]:
        """Get detailed structure of a specific sheet"""
        try:
            df = pd.read_excel(self.file_path, sheet_name=sheet_name)
            
            columns_info = []
            for col in df.columns:
                col_data = df[col].dropna()
                columns_info.append({
                    'name': str(col),
                    'dtype': str(df[col].dtype),
                    'non_null_count': len(col_data),
                    'sample_values': [str(v) for v in col_data.head(3).tolist()]
                })
            
            return {
                'sheet_name': sheet_name,
                'rows': len(df),
                'columns': len(df.columns),
                'columns_info': columns_info
            }
        except Exception as e:
            return {'error': str(e)}
    
    def get_sheet_data_preview(self, sheet_name: str, num_rows: int = 10) -> Dict[str, Any]:
        """Get a preview of data from a sheet"""
        try:
            df = pd.read_excel(self.file_path, sheet_name=sheet_name, nrows=num_rows)
            
            # Convert to list of dicts for JSON serialization
            records = df.fillna('').astype(str).to_dict('records')
            
            return {
                'sheet_name': sheet_name,
                'rows_shown': len(records),
                'columns': list(df.columns),
                'data': records
            }
        except Exception as e:
            return {'error': str(e)}
    
    def analyze_formulas_and_patterns(self, sheet_name: str) -> Dict[str, Any]:
        """Analyze patterns in the data to infer what formulas might be used"""
        try:
            df = pd.read_excel(self.file_path, sheet_name=sheet_name)
            
            analysis = {
                'sheet_name': sheet_name,
                'numeric_columns': [],
                'text_columns': [],
                'date_columns': [],
                'potential_calculations': []
            }
            
            for col in df.columns:
                dtype = str(df[col].dtype)
                col_name = str(col).lower()
                
                if 'float' in dtype or 'int' in dtype:
                    analysis['numeric_columns'].append(str(col))
                    
                    # Check for potential sum columns
                    if any(word in col_name for word in ['total', 'sum', 'subtotal']):
                        analysis['potential_calculations'].append(f"SUM formula likely for '{col}'")
                    
                    # Check for percentage columns
                    if any(word in col_name for word in ['%', 'percent', 'rate', 'margin']):
                        analysis['potential_calculations'].append(f"Percentage calculation for '{col}'")
                
                elif 'datetime' in dtype:
                    analysis['date_columns'].append(str(col))
                else:
                    analysis['text_columns'].append(str(col))
            
            return analysis
        except Exception as e:
            return {'error': str(e)}


# ============================================================================
# GPT-5 TOOL DEFINITIONS (OpenAI Function Calling Format)
# ============================================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_file_info",
            "description": "Get basic information about the Excel file (name, size, modification date)",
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
            "name": "list_sheets",
            "description": "List all worksheets in the Excel file with their column counts",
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
            "name": "get_sheet_structure",
            "description": "Get detailed structure of a specific worksheet including column names, data types, and sample values",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the worksheet to analyze"
                    }
                },
                "required": ["sheet_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_sheet_data_preview",
            "description": "Get a preview of the actual data in a worksheet",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the worksheet"
                    },
                    "num_rows": {
                        "type": "integer",
                        "description": "Number of rows to preview (default 10)",
                        "default": 10
                    }
                },
                "required": ["sheet_name"]
            }
        }
    },
    {
        "type": "function", 
        "function": {
            "name": "analyze_formulas_and_patterns",
            "description": "Analyze data patterns to infer what formulas and calculations are likely used",
            "parameters": {
                "type": "object",
                "properties": {
                    "sheet_name": {
                        "type": "string",
                        "description": "Name of the worksheet to analyze"
                    }
                },
                "required": ["sheet_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_task_and_rubric",
            "description": "Create the final task specification and evaluation rubric based on analysis. Call this after exploring all sheets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_title": {
                        "type": "string",
                        "description": "Title for the task"
                    },
                    "difficulty": {
                        "type": "string",
                        "enum": ["beginner", "intermediate", "advanced"],
                        "description": "Difficulty level"
                    },
                    "sheets_to_create": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "description": {"type": "string"},
                                "required_fields": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "field_name": {"type": "string"},
                                            "field_type": {"type": "string"},
                                            "example_value": {"type": "string"},
                                            "validation": {"type": "string"}
                                        }
                                    }
                                },
                                "required_formulas": {
                                    "type": "array",
                                    "items": {"type": "string"}
                                }
                            }
                        },
                        "description": "List of sheets the student must create"
                    },
                    "rubric_criteria": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "category": {"type": "string", "description": "Category like 'Structure', 'Formulas', 'Data'"},
                                "criterion": {"type": "string", "description": "What to check - be specific"},
                                "check_type": {"type": "string", "enum": ["exists", "formula", "value", "link"], "description": "Type of check"},
                                "sheet_name": {"type": "string", "description": "Which sheet to check"},
                                "cell_or_range": {"type": "string", "description": "Cell reference or column name to check"},
                                "expected": {"type": "string", "description": "Expected value, formula pattern, or condition"},
                                "points": {"type": "integer", "description": "Points for this check (1-5)"}
                            },
                            "required": ["category", "criterion", "check_type", "points"]
                        },
                        "description": "Specific binary checkable grading criteria"
                    }
                },
                "required": ["task_title", "difficulty", "sheets_to_create", "rubric_criteria"]
            }
        }
    }
]


# ============================================================================
# TASK AGENT - Main Agent Class
# ============================================================================

class TaskAgent:
    """GPT-5 powered agent for creating Excel tasks and rubrics"""
    
    def __init__(self, xlsx_path: str):
        self.xlsx_path = xlsx_path
        self.explorer = ExcelExplorer(xlsx_path)
        self.client = LLMClient()
        self.conversation_history = []
        self.task_result = None
        
    def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool and return result as string"""
        
        print(f"  🔧 Executing: {tool_name}")
        if arguments:
            print(f"     Args: {json.dumps(arguments, indent=2)[:200]}")
        
        try:
            if tool_name == "get_file_info":
                result = self.explorer.get_file_info()
            
            elif tool_name == "list_sheets":
                result = self.explorer.list_sheets()
            
            elif tool_name == "get_sheet_structure":
                result = self.explorer.get_sheet_structure(arguments['sheet_name'])
            
            elif tool_name == "get_sheet_data_preview":
                num_rows = arguments.get('num_rows', 10)
                result = self.explorer.get_sheet_data_preview(arguments['sheet_name'], num_rows)
            
            elif tool_name == "analyze_formulas_and_patterns":
                result = self.explorer.analyze_formulas_and_patterns(arguments['sheet_name'])
            
            elif tool_name == "create_task_and_rubric":
                # This is the final output - store it
                self.task_result = arguments
                result = {"status": "success", "message": "Task and rubric created successfully"}
            
            else:
                result = {"error": f"Unknown tool: {tool_name}"}
            
            result_str = json.dumps(result, indent=2, default=str)
            print(f"     ✅ Result: {result_str[:300]}...")
            return result_str
            
        except Exception as e:
            error_result = {"error": str(e)}
            print(f"     ❌ Error: {e}")
            return json.dumps(error_result)
    
    def run(self) -> Dict[str, Any]:
        """Run the agent to explore file and create task/rubric"""
        
        print(f"\n{'='*70}")
        print(f"🤖 TASK AGENT - Starting Analysis")
        print(f"📄 File: {self.xlsx_path}")
        print(f"{'='*70}\n")
        
        # Get file info first
        file_info = self.explorer.get_file_info()
        sheets = self.explorer.list_sheets()
        
        print(f"📊 File Info: {file_info['filename']} ({file_info['size_kb']} KB)")
        print(f"📋 Worksheets: {len(sheets)}")
        for s in sheets:
            if 'error' not in s:
                print(f"   • {s['name']} ({s['columns']} columns)")
        
        # Build the prompt for GPT-5
        system_prompt = """You are an expert financial modeling instructor creating Excel-based assignments.

Your task is to:
1. Explore the Excel file using tools
2. Create a task specification for students to recreate it FROM SCRATCH
3. Create a grading rubric with BINARY CHECKABLE criteria

IMPORTANT REQUIREMENTS:
- Task must be SELF-CONTAINED (students won't see the original file)
- Include field names, types, and example values
- Keep it concise - focus on the 5-6 MOST IMPORTANT sheets
- Limit to 25-35 rubric criteria total

RUBRIC CRITERIA MUST BE DIRECTLY CHECKABLE:
Each rubric item should be a binary YES/NO check that can be verified programmatically:

GOOD examples (specific, checkable):
- "Sheet 'Income Statement' exists" (check_type: exists)
- "Cell B5 contains 'Revenue' label" (check_type: value)
- "Column B contains formula referencing Assumptions sheet" (check_type: formula)
- "Net Income row uses SUM formula" (check_type: formula)
- "Total Assets equals Total Liabilities + Equity" (check_type: formula)

BAD examples (vague, not checkable):
- "Good formatting" 
- "Correct calculations"
- "Professional appearance"

Use these check_types:
- exists: Check if sheet/cell/range exists
- value: Check if specific value or label is present
- formula: Check if cell contains a formula (optionally matching pattern)
- link: Check if cell references another sheet"""

        user_prompt = f"""Analyze this Excel file and create a task specification and rubric:

File: {file_info['filename']}
Sheets: {json.dumps([s['name'] for s in sheets if 'error' not in s])}

Steps:
1. Use get_sheet_structure on the 5-6 most important sheets
2. Use get_sheet_data_preview to see sample data
3. Call create_task_and_rubric with specifications

Focus on core financial sheets (Income Statement, Balance Sheet, Cash Flow, DCF, etc.)
Keep the output concise."""

        # Initialize conversation
        self.conversation_history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Run GPT-5 conversation loop
        max_iterations = 15
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n🔄 GPT-5 Iteration {iteration}")
            
            try:
                # Build request for GPT-4o model (more reliable, supports tools)
                request = {
                    "messages": self.conversation_history,
                    "tools": TOOLS,
                    "tool_choice": "auto",
                    "max_tokens": 4096
                }
                
                # Use GPT-4o which supports chat endpoint and function calling
                # With rate limit retry logic
                response = None
                for retry in range(MAX_RATE_LIMIT_RETRIES):
                    response = self.client.send_request(
                        model_name="dev-gpt-4o-2024-05-13-chat-completions",
                        request=request,
                        endpoint="chat"
                    )
                    
                    # Check for rate limit error
                    if response and response.get('error'):
                        error_msg = str(response.get('error', '')).lower()
                        if 'rate' in error_msg or '429' in error_msg or 'limit' in error_msg:
                            print(f"⏳ Rate limited. Waiting {RATE_LIMIT_WAIT_SECONDS} seconds... (retry {retry+1}/{MAX_RATE_LIMIT_RETRIES})")
                            time.sleep(RATE_LIMIT_WAIT_SECONDS)
                            continue
                    break
                
                if not response or 'choices' not in response:
                    # Check if it's a rate limit issue in the raw response
                    if response:
                        error_info = response.get('error', {})
                        if isinstance(error_info, dict):
                            error_msg = error_info.get('message', '').lower()
                        else:
                            error_msg = str(error_info).lower()
                        if 'rate' in error_msg or '429' in str(response) or 'limit' in error_msg:
                            print(f"⏳ Rate limited (no choices). Waiting {RATE_LIMIT_WAIT_SECONDS} seconds...")
                            time.sleep(RATE_LIMIT_WAIT_SECONDS)
                            continue
                    print(f"❌ Invalid response from GPT-5")
                    break
                
                choice = response['choices'][0]
                message = choice['message']
                finish_reason = choice.get('finish_reason', '')
                
                # Check for chain-of-thought summary
                if 'cot_summary' in message and message['cot_summary']:
                    cot = message['cot_summary']
                    # Clean up the cot_summary
                    cot_clean = cot.replace('<|im_sep|>', '\n').strip()
                    if cot_clean:
                        print(f"💭 GPT-5 Thinking: {cot_clean[:200]}...")
                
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
                    
                    # Execute each tool
                    for tool_call in tool_calls:
                        tool_name = tool_call['function']['name']
                        try:
                            arguments = json.loads(tool_call['function']['arguments']) if tool_call['function']['arguments'] else {}
                        except json.JSONDecodeError as e:
                            print(f"  ⚠️ JSON parse error for {tool_name}, skipping: {e}")
                            continue
                        
                        result = self.execute_tool(tool_name, arguments)
                        
                        # Add tool result to history
                        self.conversation_history.append({
                            "role": "tool",
                            "tool_call_id": tool_call['id'],
                            "content": result
                        })
                        
                        # Check if we got the final task
                        if tool_name == "create_task_and_rubric" and self.task_result:
                            print(f"\n✅ Task and rubric created!")
                            return self.format_final_output()
                
                # Handle text response (no tool calls)
                elif message.get('content'):
                    print(f"💬 GPT-5: {message['content'][:300]}...")
                    self.conversation_history.append({
                        "role": "assistant",
                        "content": message['content']
                    })
                    
                    # If finish_reason is 'stop', we're done
                    if finish_reason == 'stop':
                        break
                
                else:
                    print(f"⚠️ Empty response from GPT-5")
                    break
                    
            except Exception as e:
                error_str = str(e).lower()
                # Check if it's a rate limit error
                if 'rate' in error_str or '429' in error_str or 'limit' in error_str or 'too many' in error_str:
                    print(f"⏳ Rate limit error: {e}")
                    print(f"   Waiting {RATE_LIMIT_WAIT_SECONDS} seconds before retry...")
                    time.sleep(RATE_LIMIT_WAIT_SECONDS)
                    continue  # Retry this iteration
                print(f"❌ Error in iteration {iteration}: {e}")
                import traceback
                traceback.print_exc()
                break
        
        # If we didn't get a task result, return what we have
        if self.task_result:
            return self.format_final_output()
        else:
            return {"error": "Failed to generate task and rubric"}
    
    def format_final_output(self) -> Dict[str, Any]:
        """Format the final task and rubric output"""
        
        if not self.task_result:
            return {"error": "No task result available"}
        
        task = {
            "task_id": f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "title": self.task_result.get('task_title', 'Untitled Task'),
            "source_file": self.xlsx_path,
            "difficulty": self.task_result.get('difficulty', 'intermediate'),
            "sheets_to_create": self.task_result.get('sheets_to_create', []),
            "generated_at": datetime.now().isoformat()
        }
        
        rubric = {
            "rubric_id": f"rubric_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "task_id": task['task_id'],
            "criteria": self.task_result.get('rubric_criteria', []),
            "total_points": sum(c.get('points', 0) for c in self.task_result.get('rubric_criteria', [])),
            "generated_at": datetime.now().isoformat()
        }
        
        return {
            "status": "success",
            "task": task,
            "rubric": rubric
        }


def generate_student_task_document(task: dict, rubric: dict) -> str:
    """Generate a human-readable task document for students - high-level paragraph style"""
    
    lines = []
    
    # Header
    lines.append("=" * 80)
    lines.append("EXCEL FINANCIAL MODELING ASSIGNMENT")
    lines.append("=" * 80)
    lines.append("")
    
    # Title and basic info - clean up title for display
    raw_title = task['title']
    display_title = raw_title.replace("Recreate ", "").replace("Create ", "").replace("create ", "")
    # Make sure title starts with proper article if needed
    if display_title.lower().startswith("a ") or display_title.lower().startswith("an "):
        display_title = display_title[2:].strip() if display_title.lower().startswith("a ") else display_title[3:].strip()
    
    lines.append(f"Assignment: {raw_title}")
    lines.append(f"Difficulty: {task['difficulty'].upper()}")
    lines.append(f"Total Points: {rubric['total_points']}")
    lines.append("")
    
    # High-level overview paragraph
    lines.append("-" * 80)
    lines.append("ASSIGNMENT OVERVIEW")
    lines.append("-" * 80)
    lines.append("")
    
    sheet_names = [s['name'] for s in task['sheets_to_create']]
    sheet_list = ", ".join(sheet_names[:-1]) + f", and {sheet_names[-1]}" if len(sheet_names) > 1 else sheet_names[0]
    
    overview = f"""In this assignment, you will build a comprehensive financial model from scratch 
in Microsoft Excel. Your task is to create a fully functional {display_title} that 
demonstrates your understanding of financial modeling principles, Excel formulas, 
and professional spreadsheet design.

You will create {len(task['sheets_to_create'])} interconnected worksheets: {sheet_list}. 
These sheets should work together as an integrated financial model where changes 
to assumptions automatically flow through to all dependent calculations.

This is a practical exercise designed to simulate real-world financial modeling 
work. You should approach it as if you were building a model for a client or 
employer who needs to understand and use your work."""
    
    lines.append(overview)
    lines.append("")
    
    # Model structure section
    lines.append("-" * 80)
    lines.append("MODEL STRUCTURE")
    lines.append("-" * 80)
    lines.append("")
    lines.append("Your model should include the following worksheets:")
    lines.append("")
    
    for i, sheet in enumerate(task['sheets_to_create'], 1):
        sheet_name = sheet['name']
        description = sheet.get('description', '')
        
        # Create a more meaningful description based on sheet name
        if 'IS' in sheet_name or 'Income' in sheet_name.lower():
            desc = "Contains revenue, expenses, and profitability metrics. Include line items for revenue, cost of goods sold, gross profit, operating expenses, and net income."
        elif 'BS' in sheet_name or 'Balance' in sheet_name.lower():
            desc = "Shows the company's assets, liabilities, and shareholders' equity. Assets should equal liabilities plus equity at all times."
        elif 'CF' in sheet_name or 'Cash' in sheet_name.lower():
            desc = "Tracks cash flows from operating, investing, and financing activities. The ending cash balance should tie to the balance sheet."
        elif 'DCF' in sheet_name or 'Valuation' in sheet_name.lower():
            desc = "Calculates the intrinsic value using discounted cash flow methodology. Include free cash flow projections, discount rate assumptions, and terminal value."
        elif 'Assumption' in sheet_name.lower():
            desc = "Central location for all model inputs and assumptions. Other sheets should reference this sheet for key drivers."
        elif 'Debt' in sheet_name.lower():
            desc = "Models the company's debt obligations including principal, interest, and repayment schedules."
        elif 'Working Capital' in sheet_name.lower():
            desc = "Calculates working capital requirements based on days outstanding for receivables, inventory, and payables."
        elif 'Quarterly' in sheet_name:
            desc = f"Quarterly breakdown of {description.lower() if description else 'financial data'}. Quarterly figures should sum to annual totals."
        else:
            desc = description if description else "Supporting calculations and schedules for the financial model."
        
        lines.append(f"{i}. {sheet_name}")
        lines.append(f"   {desc}")
        lines.append("")
    
    # Key requirements section
    lines.append("-" * 80)
    lines.append("KEY REQUIREMENTS")
    lines.append("-" * 80)
    lines.append("")
    
    requirements = """Your model must meet the following standards:

1. FORMULA INTEGRITY: Use Excel formulas throughout - do not hardcode calculated 
   values. All calculations should update automatically when inputs change.

2. CELL REFERENCES: Link cells across worksheets appropriately. For example, 
   net income from the Income Statement should flow to the Cash Flow Statement 
   and Balance Sheet retained earnings.

3. BALANCE SHEET CHECK: Your balance sheet must balance (Assets = Liabilities + Equity). 
   Include a check cell that confirms this.

4. CASH FLOW TIE-OUT: The ending cash balance on the Cash Flow Statement should 
   equal the cash line on the Balance Sheet.

5. PROFESSIONAL FORMATTING: Apply consistent formatting including:
   - Clear headers and labels
   - Appropriate number formats (currency, percentages, dates)
   - Readable font sizes and column widths
   - Color coding to distinguish inputs from calculations

6. MODEL FLEXIBILITY: The model should be dynamic - changing key assumptions 
   should automatically recalculate all dependent values."""
   
    lines.append(requirements)
    lines.append("")
    
    # Evaluation criteria - group by category
    lines.append("-" * 80)
    lines.append("EVALUATION CRITERIA")
    lines.append("-" * 80)
    lines.append("")
    lines.append(f"Your submission will be evaluated on {len(rubric['criteria'])} checks")
    lines.append(f"for a total of {rubric['total_points']} points:")
    lines.append("")
    
    # Group criteria by category
    categories = {}
    for criterion in rubric['criteria']:
        cat = criterion.get('category', 'General')
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(criterion)
    
    for category, criteria in categories.items():
        cat_points = sum(c.get('points', 0) for c in criteria)
        lines.append(f"  {category} ({cat_points} points):")
        for c in criteria:
            crit_text = c.get('criterion', 'Unknown')
            points = c.get('points', 0)
            sheet = c.get('sheet_name', '')
            sheet_info = f" [{sheet}]" if sheet else ""
            lines.append(f"    □ {crit_text}{sheet_info} ({points} pt{'s' if points > 1 else ''})")
        lines.append("")
    
    lines.append("")
    
    # Submission instructions
    lines.append("-" * 80)
    lines.append("SUBMISSION INSTRUCTIONS")
    lines.append("-" * 80)
    lines.append("")
    
    submission = """1. Create your model in a single Excel workbook (.xlsx format)

2. Name your worksheets exactly as specified in the Model Structure section

3. Ensure all formulas are working and the model calculates correctly

4. Review your work against the evaluation criteria before submitting

5. Submit your completed .xlsx file by the deadline"""
    
    lines.append(submission)
    lines.append("")
    
    # Tips
    lines.append("-" * 80)
    lines.append("TIPS FOR SUCCESS")
    lines.append("-" * 80)
    lines.append("")
    
    tips = """• Start by setting up all your worksheet tabs first, then build out each section

• Build the Income Statement first, then Balance Sheet, then Cash Flow Statement

• Use named ranges for key assumptions to make formulas more readable

• Test your model by changing inputs and verifying calculations update correctly

• Save your work frequently and keep a backup copy

• If you get stuck, break down the problem into smaller pieces

• Review financial modeling best practices and Excel shortcuts to work efficiently"""
    
    lines.append(tips)
    lines.append("")
    
    # Footer
    lines.append("=" * 80)
    lines.append("Good luck!")
    lines.append("=" * 80)
    
    return "\n".join(lines)


# ============================================================================# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def process_single_file(xlsx_path: str) -> bool:
    """Process a single xlsx file. Returns True on success."""
    
    print(f"\n{'#'*70}")
    print(f"# Processing: {os.path.basename(xlsx_path)}")
    print(f"{'#'*70}")
    
    try:
        agent = TaskAgent(xlsx_path)
        result = agent.run()
        
        if result.get('status') == 'success':
            task = result['task']
            rubric = result['rubric']
            
            print(f"\n{'='*70}")
            print(f"✅ TASK GENERATION COMPLETE")
            print(f"{'='*70}")
            print(f"\n📋 TASK: {task['title']}")
            print(f"🎯 Difficulty: {task['difficulty']}")
            print(f"📊 Sheets to create: {len(task['sheets_to_create'])}")
            
            for sheet in task['sheets_to_create']:
                print(f"\n  📄 {sheet['name']}")
                print(f"     {sheet.get('description', 'No description')}")
                fields = sheet.get('required_fields', [])
                if fields:
                    print(f"     Fields: {len(fields)}")
                    for f in fields[:3]:
                        print(f"       • {f.get('field_name', 'Unknown')} ({f.get('field_type', 'unknown')})")
                    if len(fields) > 3:
                        print(f"       ... and {len(fields)-3} more")
            
            print(f"\n📊 RUBRIC: {rubric['total_points']} total points")
            print(f"   Criteria: {len(rubric['criteria'])}")
            for c in rubric['criteria'][:5]:
                print(f"   • {c.get('criterion', 'Unknown')} ({c.get('points', 0)} pts)")
            if len(rubric['criteria']) > 5:
                print(f"   ... and {len(rubric['criteria'])-5} more criteria")
            
            # Save to files
            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)
            
            # Create safe filename from source file
            source_name = Path(xlsx_path).stem.replace(" ", "_")[:50]
            
            # Save JSON files
            task_file = output_dir / f"task_{source_name}.json"
            with open(task_file, 'w') as f:
                json.dump(task, f, indent=2)
            print(f"\n💾 Task JSON saved: {task_file}")
            
            rubric_file = output_dir / f"rubric_{source_name}.json"
            with open(rubric_file, 'w') as f:
                json.dump(rubric, f, indent=2)
            print(f"💾 Rubric JSON saved: {rubric_file}")
            
            # Generate and save student-readable text file
            student_doc = generate_student_task_document(task, rubric)
            text_file = output_dir / f"assignment_{source_name}.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(student_doc)
            print(f"📄 Student Assignment saved: {text_file}")
            
            return True
        else:
            print(f"\n❌ Failed: {result.get('error', 'Unknown error')}")
            return False
            
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main entry point - supports single file or batch processing"""
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python task_agent.py <path_to_xlsx_file>     # Process single file")
        print("  python task_agent.py --batch <directory>     # Process all xlsx in directory")
        print("\nExamples:")
        print("  python task_agent.py '../Finance/Box IPO Financial Model.xlsx'")
        print("  python task_agent.py --batch '../Finance'")
        sys.exit(1)
    
    # Check for batch mode
    if sys.argv[1] == "--batch":
        if len(sys.argv) < 3:
            print("❌ Please specify directory for batch processing")
            sys.exit(1)
        
        directory = sys.argv[2]
        if not os.path.isabs(directory):
            directory = os.path.abspath(directory)
        
        if not os.path.isdir(directory):
            print(f"❌ Not a directory: {directory}")
            sys.exit(1)
        
        print(f"🚀 Batch Processing Mode")
        print(f"📁 Directory: {directory}")
        
        # Find all xlsx files
        xlsx_files = list(Path(directory).glob("*.xlsx")) + list(Path(directory).glob("*.xls"))
        
        if not xlsx_files:
            print(f"❌ No Excel files found in {directory}")
            sys.exit(1)
        
        print(f"📊 Found {len(xlsx_files)} Excel files")
        
        # Check for existing tasks to skip
        output_dir = Path(__file__).parent / "output"
        verified_dir = output_dir / "verified"
        existing_tasks = set()
        
        for task_file in output_dir.glob("task_*.json"):
            existing_tasks.add(task_file.stem.replace("task_", "").lower())
        if verified_dir.exists():
            for task_file in verified_dir.glob("task_*.json"):
                existing_tasks.add(task_file.stem.replace("task_", "").lower())
        
        # Filter to only unprocessed files
        def normalize_name(name: str) -> str:
            """Normalize filename for comparison"""
            return name.replace(" ", "_").replace("-", "_").replace("&", "_").lower()
        
        files_to_process = []
        for xlsx_file in xlsx_files:
            normalized = normalize_name(xlsx_file.stem)
            # Check if any existing task matches this file
            already_done = any(normalize_name(t) in normalized or normalized in normalize_name(t) 
                              for t in existing_tasks)
            if not already_done:
                files_to_process.append(xlsx_file)
        
        print(f"⏭️  Skipping {len(xlsx_files) - len(files_to_process)} already processed files")
        print(f"📋 Processing {len(files_to_process)} remaining files")
        
        if not files_to_process:
            print("✅ All files already processed!")
            sys.exit(0)
        
        # Process each file
        success_count = 0
        fail_count = 0
        skip_count = len(xlsx_files) - len(files_to_process)
        
        for i, xlsx_file in enumerate(files_to_process, 1):
            print(f"\n[{i}/{len(files_to_process)}] Processing {xlsx_file.name}...")
            if process_single_file(str(xlsx_file)):
                success_count += 1
            else:
                fail_count += 1
        
        # Summary
        print(f"\n{'='*70}")
        print(f"📊 BATCH PROCESSING COMPLETE")
        print(f"{'='*70}")
        print(f"⏭️  Skipped (already done): {skip_count}")
        print(f"✅ Successful: {success_count}")
        print(f"❌ Failed: {fail_count}")
        print(f"📁 Output directory: output/")
        
    else:
        # Single file mode
        xlsx_path = sys.argv[1]
        
        if not os.path.isabs(xlsx_path):
            xlsx_path = os.path.abspath(xlsx_path)
        
        print(f"🚀 Starting Task Agent")
        print(f"📄 Input file: {xlsx_path}")
        
        if not process_single_file(xlsx_path):
            sys.exit(1)


if __name__ == "__main__":
    main()
