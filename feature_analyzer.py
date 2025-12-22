#!/usr/bin/env python3
"""
AI-Powered PR Feature Grouping Analyzer for Open edX
Uses LLM to intelligently group PRs by actual features and functionality
"""

import argparse
import csv
import json
import os
import sys
from typing import List, Dict

import anthropic


class PRFeatureAnalyzer:
    """Analyzes PRs and groups them by features using Claude AI"""
    
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5-20250514"):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_prs_per_batch = None  # None means process all PRs in one batch
    
    def read_prs(self, input_file: str) -> List[Dict]:
        """Read PRs from grouped CSV file"""
        prs = []
        
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                prs.append({
                    'pr_id': row['PR_ID'],
                    'title': row['PR_Title'],
                    'file_count': int(row['FileCount']),
                    'categories': row['Categories'].split('|'),
                    'files': row['Files'].split('|')
                })
        
        print(f"✔ Read {len(prs)} PRs from {input_file}")
        return prs
    
    def create_analysis_prompt(self, prs: List[Dict]) -> str:
        """Create a detailed prompt for Claude to analyze PRs"""
        
        prompt = """You are an expert Open edX platform analyst with deep knowledge of the edx-platform codebase architecture, components, and common customization patterns.

Your task is to analyze a list of Pull Requests and group them into **logical feature groups** based on their actual functionality and purpose, not just their file locations.

## Context about Open edX Architecture:

Open edX is divided into several key areas:
- **LMS (Learning Management System)**: Student-facing features, course content, progress tracking, certificates, grades
- **CMS/Studio**: Course authoring, content creation, course structure editing
- **XBlocks**: Modular course content components (video, problem, HTML, discussion, etc.)
- **APIs**: REST APIs, mobile APIs, external integrations
- **Authentication & Authorization**: User management, SSO, permissions, OAuth
- **Course Discovery & Catalog**: Course search, filtering, recommendations
- **Analytics & Reporting**: Student data, course analytics, business intelligence
- **Payments & E-commerce**: Shopping cart, payment processing, subscriptions
- **Notifications & Communications**: Email, push notifications, announcements
- **Theming & Branding**: UI customization, styling, white-labeling
- **Internationalization (i18n)**: Translations, localization, RTL support
- **Performance & Infrastructure**: Caching, database optimization, CDN integration
- **Accessibility**: WCAG compliance, screen reader support
- **Mobile**: Mobile app support, responsive design
- **Integrations**: Third-party tools (Zoom, plagiarism detection, proctoring, LTI)
- **Admin & Operations**: Django admin, staff tools, course operations
- **Search**: Course search, content indexing (Elasticsearch)
- **Video**: Video upload, transcoding, transcripts, subtitles
- **Forums/Discussions**: Discussion boards, threads, moderation
- **Cohorts & Teams**: Student grouping, team assignments
- **Program Management**: Multi-course programs, pathways, micromasters
- **Credentials**: Certificates, badges, digital credentials
- **Enrollment**: Course registration, access control, waitlists
- **Calendar & Scheduling**: Course schedules, deadlines, time zones

## Analysis Instructions:

For each PR, consider:
1. **Primary Purpose**: What is the main functionality being added/modified?
2. **Component Affected**: Which Open edX subsystem is primarily impacted?
3. **Related PRs**: Which other PRs in this list are working toward the same feature or goal?
4. **User Impact**: Does this affect students, instructors, admins, or system operations?

## Important Guidelines:

- **Group by FUNCTIONALITY, not file location**: PRs touching different folders can be part of the same feature
- **Be specific**: Instead of "LMS Changes", use "Course Enrollment Improvements" or "Video Player Enhancement"
- **Identify patterns**: Look for PRs that together implement a cohesive feature (e.g., API + UI + database changes)
- **Consider dependencies**: PRs that depend on each other likely belong together
- **Merge granular changes**: Small bug fixes or tweaks to the same feature should be grouped together
- **Separate unrelated changes**: Don't lump everything into generic categories

## Output Format:

Provide your analysis as a JSON array of feature groups. Each group should have:
- **feature_name**: Clear, descriptive name (e.g., "SCORM Content Support", "Mobile API v2 Enhancement")
- **description**: 1-2 sentence explanation of what this feature does
- **impact_area**: Primary area affected (LMS, CMS, API, Infrastructure, etc.)
- **user_facing**: true/false - does this directly affect end users?
- **pr_ids**: Array of PR IDs that belong to this group

Example output structure:
```json
[
  {
    "feature_name": "Enhanced Video Transcription Support",
    "description": "Adds automatic video transcription generation and multi-language subtitle support with improved player controls.",
    "impact_area": "LMS - Video",
    "user_facing": true,
    "pr_ids": ["12345", "12347", "12356"]
  },
  {
    "feature_name": "Course Analytics Dashboard Redesign",
    "description": "Modernizes the instructor analytics dashboard with real-time data visualization and export capabilities.",
    "impact_area": "LMS - Analytics",
    "user_facing": true,
    "pr_ids": ["12348", "12350"]
  }
]
```

## PRs to Analyze:

"""
        
        # Add PR details
        for pr in prs:
            # Get unique categories
            unique_cats = list(dict.fromkeys(pr['categories']))
            
            # Sample files (first 10 to avoid token bloat)
            sample_files = pr['files'][:10]
            files_preview = '\n    '.join(sample_files)
            if len(pr['files']) > 10:
                files_preview += f"\n    ... and {len(pr['files']) - 10} more files"
            
            prompt += f"""
PR #{pr['pr_id']}: {pr['title']}
  Categories: {', '.join(unique_cats)}
  Files changed: {pr['file_count']}
  Sample files:
    {files_preview}
"""
        
        prompt += """

Now, analyze these PRs and group them into logical feature groups. Return ONLY the JSON array, no additional text or explanation.
"""
        
        return prompt
    
    def analyze_batch(self, prs: List[Dict], batch_num: int, total_batches: int) -> List[Dict]:
        """Analyze a batch of PRs using Claude"""
        
        print(f"\n{'='*70}")
        print(f"Analyzing batch {batch_num}/{total_batches} ({len(prs)} PRs)...")
        print(f"{'='*70}")
        
        prompt = self.create_analysis_prompt(prs)
        
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=8000,
                temperature=0.3,  # Lower temperature for more consistent analysis
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            response_text = message.content[0].text
            
            # Extract JSON from response (handle markdown code blocks)
            json_text = response_text.strip()
            if json_text.startswith("```json"):
                json_text = json_text[7:]
            if json_text.startswith("```"):
                json_text = json_text[3:]
            if json_text.endswith("```"):
                json_text = json_text[:-3]
            json_text = json_text.strip()
            
            feature_groups = json.loads(json_text)
            
            print(f"✔ Identified {len(feature_groups)} feature groups in this batch")
            for group in feature_groups:
                print(f"  - {group['feature_name']}: {len(group['pr_ids'])} PRs")
            
            return feature_groups
        
        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse JSON response: {e}")
            print(f"Response was: {response_text[:500]}...")
            return []
        except Exception as e:
            print(f"❌ Error during analysis: {e}")
            return []
    
    def analyze_all_prs(self, prs: List[Dict]) -> List[Dict]:
        """Analyze all PRs in batches (or all at once if batch size is None) and combine results"""
        
        all_feature_groups = []
        
        # If no batch size specified, process all PRs at once
        if self.max_prs_per_batch is None:
            print(f"\n{'='*70}")
            print(f"Analyzing all {len(prs)} PRs in a single batch...")
            print(f"{'='*70}")
            
            batch_groups = self.analyze_batch(prs, 1, 1)
            all_feature_groups.extend(batch_groups)
            return all_feature_groups
        
        # Otherwise, split into batches
        total_batches = (len(prs) + self.max_prs_per_batch - 1) // self.max_prs_per_batch
        
        for i in range(0, len(prs), self.max_prs_per_batch):
            batch = prs[i:i + self.max_prs_per_batch]
            batch_num = (i // self.max_prs_per_batch) + 1
            
            batch_groups = self.analyze_batch(batch, batch_num, total_batches)
            all_feature_groups.extend(batch_groups)
        
        # If we had multiple batches, do a final consolidation pass
        if total_batches > 1:
            print(f"\n{'='*70}")
            print("Consolidating feature groups across all batches...")
            print(f"{'='*70}")
            all_feature_groups = self.consolidate_groups(all_feature_groups)
        
        return all_feature_groups
    
    def consolidate_groups(self, groups: List[Dict]) -> List[Dict]:
        """Consolidate similar feature groups from different batches"""
        
        # Create a prompt to merge similar groups
        consolidation_prompt = f"""You have analyzed PRs in multiple batches and identified these feature groups:

{json.dumps(groups, indent=2)}

Some of these groups might be describing the same or very similar features but were identified separately because PRs were analyzed in different batches.

Your task: Merge any groups that are clearly about the same feature or closely related functionality.

Rules:
1. Merge groups with similar feature_names and descriptions
2. Combine their pr_ids arrays (remove duplicates)
3. Keep the most descriptive feature_name and description
4. Don't merge groups that are genuinely different features
5. Maintain all original PR IDs - don't lose any

Return the consolidated list as a JSON array in the same format.
Return ONLY the JSON array, no additional text.
"""
        
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=8000,
                temperature=0.3,
                messages=[
                    {
                        "role": "user",
                        "content": consolidation_prompt
                    }
                ]
            )
            
            response_text = message.content[0].text.strip()
            
            # Extract JSON
            json_text = response_text
            if json_text.startswith("```json"):
                json_text = json_text[7:]
            if json_text.startswith("```"):
                json_text = json_text[3:]
            if json_text.endswith("```"):
                json_text = json_text[:-3]
            json_text = json_text.strip()
            
            consolidated_groups = json.loads(json_text)
            
            print(f"✔ Consolidated to {len(consolidated_groups)} feature groups")
            
            return consolidated_groups
        
        except Exception as e:
            print(f"⚠ Consolidation failed: {e}")
            print("  Returning original groups")
            return groups
    
    def write_feature_report(self, feature_groups: List[Dict], output_file: str, prs_dict: Dict[str, Dict]):
        """Write comprehensive feature analysis report"""
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("# Open edX PR Feature Analysis Report\n\n")
            f.write(f"Total Feature Groups Identified: {len(feature_groups)}\n\n")
            
            # Sort by number of PRs (descending)
            sorted_groups = sorted(feature_groups, key=lambda x: len(x['pr_ids']), reverse=True)
            
            for idx, group in enumerate(sorted_groups, 1):
                f.write(f"## {idx}. {group['feature_name']}\n\n")
                f.write(f"**Description:** {group['description']}\n\n")
                f.write(f"**Impact Area:** {group['impact_area']}\n\n")
                f.write(f"**User Facing:** {'Yes' if group['user_facing'] else 'No'}\n\n")
                f.write(f"**Number of PRs:** {len(group['pr_ids'])}\n\n")
                
                f.write("**Pull Requests:**\n\n")
                for pr_id in group['pr_ids']:
                    pr = prs_dict.get(pr_id, {})
                    if pr:
                        f.write(f"- PR #{pr_id}: {pr.get('title', 'Unknown')}\n")
                        f.write(f"  - Files changed: {pr.get('file_count', 0)}\n")
                
                f.write("\n---\n\n")
        
        print(f"✔ Feature report written to {output_file}")
    
    def write_feature_csv(self, feature_groups: List[Dict], output_file: str, prs_dict: Dict[str, Dict]):
        """Write feature groups to CSV"""
        
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Feature_Name',
                'Description',
                'Impact_Area',
                'User_Facing',
                'PR_Count',
                'PR_IDs',
                'PR_Titles'
            ])
            
            for group in feature_groups:
                pr_ids = group['pr_ids']
                pr_titles = []
                
                for pr_id in pr_ids:
                    pr = prs_dict.get(pr_id, {})
                    if pr:
                        pr_titles.append(pr.get('title', 'Unknown'))
                
                writer.writerow([
                    group['feature_name'],
                    group['description'],
                    group['impact_area'],
                    'Yes' if group['user_facing'] else 'No',
                    len(pr_ids),
                    '|'.join(pr_ids),
                    '|'.join(pr_titles)
                ])
        
        print(f"✔ Feature CSV written to {output_file}")
    
    def write_pr_mapping_csv(self, feature_groups: List[Dict], output_file: str, prs_dict: Dict[str, Dict]):
        """Write a mapping of PR to Feature for easy lookup"""
        
        # Create reverse mapping
        pr_to_feature = {}
        for group in feature_groups:
            for pr_id in group['pr_ids']:
                pr_to_feature[pr_id] = {
                    'feature_name': group['feature_name'],
                    'impact_area': group['impact_area'],
                    'user_facing': group['user_facing']
                }
        
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'PR_ID',
                'PR_Title',
                'File_Count',
                'Feature_Name',
                'Impact_Area',
                'User_Facing'
            ])
            
            for pr_id, pr in prs_dict.items():
                feature_info = pr_to_feature.get(pr_id, {
                    'feature_name': 'Uncategorized',
                    'impact_area': 'Unknown',
                    'user_facing': 'Unknown'
                })
                
                writer.writerow([
                    pr_id,
                    pr.get('title', 'Unknown'),
                    pr.get('file_count', 0),
                    feature_info['feature_name'],
                    feature_info['impact_area'],
                    feature_info['user_facing']
                ])
        
        print(f"✔ PR mapping CSV written to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="AI-Powered Feature Grouping for Open edX PRs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python feature_analyzer.py --input core_prs_grouped.csv \\
    --api-key your-anthropic-api-key \\
    --output-report feature_analysis_report.md \\
    --output-csv feature_groups.csv \\
    --output-mapping pr_to_feature_mapping.csv

Environment Variables:
  ANTHROPIC_API_KEY: Can be used instead of --api-key argument
        """
    )
    
    parser.add_argument(
        '--input',
        default='core_prs_grouped.csv',
        help='Input CSV file with grouped PRs'
    )
    parser.add_argument(
        '--api-key',
        help='Anthropic API key (or set ANTHROPIC_API_KEY env var)'
    )
    parser.add_argument(
        '--model',
        default='claude-sonnet-4-5-20250514',
        help='Claude model to use (default: claude-sonnet-4-5-20250514)'
    )
    parser.add_argument(
        '--output-report',
        default='feature_analysis_report.md',
        help='Output Markdown report file'
    )
    parser.add_argument(
        '--output-csv',
        default='feature_groups.csv',
        help='Output CSV with feature groups'
    )
    parser.add_argument(
        '--output-mapping',
        default='pr_to_feature_mapping.csv',
        help='Output CSV mapping PRs to features'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Number of PRs to analyze per batch (default: None - process all at once)'
    )
    
    args = parser.parse_args()
    
    # Get API key from args or environment
    api_key = args.api_key or os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        print("❌ Error: No API key provided")
        print("   Use --api-key argument or set ANTHROPIC_API_KEY environment variable")
        sys.exit(1)
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file '{args.input}' not found")
        sys.exit(1)
    
    print("="*70)
    print("Open edX PR Feature Analysis")
    print("="*70)
    print(f"Input file: {args.input}")
    print(f"Model: {args.model}")
    print(f"Batch size: {args.batch_size if args.batch_size else 'All PRs at once'}")
    print()
    
    try:
        # Initialize analyzer
        analyzer = PRFeatureAnalyzer(api_key=api_key, model=args.model)
        if args.batch_size is not None:
            analyzer.max_prs_per_batch = args.batch_size
        
        # Read PRs
        prs = analyzer.read_prs(args.input)
        
        if not prs:
            print("❌ No PRs found in input file")
            sys.exit(1)
        
        # Create PR dictionary for quick lookup
        prs_dict = {pr['pr_id']: pr for pr in prs}
        
        # Analyze PRs
        feature_groups = analyzer.analyze_all_prs(prs)
        
        if not feature_groups:
            print("❌ No feature groups identified")
            sys.exit(1)
        
        # Write outputs
        print("\n" + "="*70)
        print("Writing outputs...")
        print("="*70)
        
        analyzer.write_feature_report(feature_groups, args.output_report, prs_dict)
        analyzer.write_feature_csv(feature_groups, args.output_csv, prs_dict)
        analyzer.write_pr_mapping_csv(feature_groups, args.output_mapping, prs_dict)
        
        # Summary
        total_prs_categorized = sum(len(g['pr_ids']) for g in feature_groups)
        print("\n" + "="*70)
        print("✔ Analysis Complete!")
        print("="*70)
        print(f"Total Feature Groups: {len(feature_groups)}")
        print(f"Total PRs Categorized: {total_prs_categorized}")
        print(f"Input PRs: {len(prs)}")
        
        if total_prs_categorized < len(prs):
            print(f"\n⚠ Warning: {len(prs) - total_prs_categorized} PRs were not categorized")
        
        # Show top features
        print("\n📊 Top 5 Features by PR Count:")
        sorted_groups = sorted(feature_groups, key=lambda x: len(x['pr_ids']), reverse=True)
        for i, group in enumerate(sorted_groups[:5], 1):
            print(f"  {i}. {group['feature_name']}: {len(group['pr_ids'])} PRs")
        
        print("\n" + "="*70)
    
    except Exception as e:
        print(f"\n❌ Fatal Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()