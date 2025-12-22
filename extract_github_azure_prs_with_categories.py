#!/usr/bin/env python3
"""
Universal PR Analyzer for Azure DevOps and GitHub
Fetches, categorizes, and analyzes pull requests with flexible configuration
"""

import argparse
import base64
import csv
import sys
from collections import defaultdict
from typing import List, Dict, Optional, Tuple
from urllib.parse import quote

import requests


class PRAnalyzer:
    """Base class for PR analysis"""
    
    def __init__(self, token: str, ignore_paths: List[str]):
        self.token = token
        self.ignore_paths = ignore_paths
        self.session = self._build_session()
    
    def _build_session(self) -> requests.Session:
        """Build authenticated session - override in subclasses"""
        raise NotImplementedError
    
    def get_all_prs(self, stop_at_pr: Optional[int] = None) -> List[Dict]:
        """Fetch all PRs - override in subclasses"""
        raise NotImplementedError
    
    def get_changed_files(self, pr_id: int) -> List[str]:
        """Get changed files for a PR - override in subclasses"""
        raise NotImplementedError
    
    def should_include_pr(self, files: List[str]) -> bool:
        """Check if PR should be included (not all files in ignore paths)"""
        if not files:
            return False
        
        # Include if ANY file is NOT in ignore paths
        for file in files:
            is_ignored = False
            for ignore_path in self.ignore_paths:
                if file.startswith(ignore_path):
                    is_ignored = True
                    break
            if not is_ignored:
                return True
        
        return False
    
    def categorize_file(self, path: str, categories: Dict[str, str]) -> str:
        """Categorize a file based on prefix patterns"""
        for prefix, category in categories.items():
            if path.startswith(prefix):
                return category
        return "CORE"
    
    def analyze_prs(
        self,
        categories: Dict[str, str],
        stop_at_pr: Optional[int] = None
    ) -> Tuple[List[Dict], Dict[str, Dict]]:
        """
        Analyze all PRs and return both detailed rows and grouped data
        
        Returns:
            Tuple of (detailed_rows, grouped_data)
        """
        prs = self.get_all_prs(stop_at_pr)
        print(f"Total PRs fetched: {len(prs)}")
        
        detailed_rows = []
        grouped = defaultdict(lambda: {
            "title": "",
            "files": [],
            "categories": []
        })
        
        for pr in prs:
            pr_id = pr["id"]
            title = pr["title"]
            print(f"\nProcessing PR #{pr_id}: {title}")
            
            files = self.get_changed_files(pr_id)
            
            if not files:
                print(" → no file changes, skip")
                continue
            
            if not self.should_include_pr(files):
                print(f" → only modifies ignored paths {self.ignore_paths}, skip")
                continue
            
            # Process each file
            for file_path in files:
                category = self.categorize_file(file_path, categories)
                detailed_rows.append([pr_id, title, category, file_path])
                
                # Also build grouped data
                grouped[pr_id]["title"] = title
                grouped[pr_id]["files"].append(file_path)
                grouped[pr_id]["categories"].append(category)
        
        return detailed_rows, grouped


class AzureDevOpsAnalyzer(PRAnalyzer):
    """Azure DevOps specific implementation"""
    
    def __init__(self, token: str, org: str, project: str, repo: str, ignore_paths: List[str]):
        self.org = org
        self.project = project
        self.repo = repo
        self.base_url = f"https://dev.azure.com/{org}/{quote(project)}/_apis/git/repositories/{repo}"
        super().__init__(token, ignore_paths)
    
    def _build_session(self) -> requests.Session:
        encoded_token = base64.b64encode(f":{self.token}".encode("ascii")).decode("ascii")
        s = requests.Session()
        s.headers.update({
            "Authorization": f"Basic {encoded_token}",
            "Accept": "application/json",
        })
        return s
    
    def get_all_prs(self, stop_at_pr: Optional[int] = None) -> List[Dict]:
        prs = []
        skip = 0
        top = 100
        
        print("Fetching PRs from Azure DevOps...")
        
        while True:
            params = {
                "api-version": "7.1-preview.1",
                "searchCriteria.status": "completed",
                "$top": top,
                "$skip": skip,
            }
            
            url = f"{self.base_url}/pullrequests"
            r = self.session.get(url, params=params)
            r.raise_for_status()
            
            data = r.json()
            items = data.get("value", [])
            
            if not items:
                break
            
            # Add items, checking for stop condition
            for item in items:
                pr_id = item["pullRequestId"]
                prs.append({
                    "id": pr_id,
                    "title": item["title"],
                    "raw": item
                })
                
                # Stop if we've reached the stop_at_pr
                if stop_at_pr and pr_id <= stop_at_pr:
                    print(f"Reached stop PR #{stop_at_pr}, stopping fetch")
                    return prs
            
            print(f"Fetched {len(prs)} PRs so far...")
            
            if len(items) < top:
                break
            
            skip += top
        
        return prs
    
    def get_changed_files(self, pr_id: int) -> List[str]:
        """
        Get changed files using PR iterations API - this gets the actual PR changes,
        not all commits which might include already-merged changes from the base branch
        """
        files = set()
        
        # First, get the list of iterations to find the latest one
        iterations_url = f"{self.base_url}/pullRequests/{pr_id}/iterations?api-version=7.1"
        
        try:
            r = self.session.get(iterations_url)
            r.raise_for_status()
            iterations = r.json().get("value", [])
            
            if not iterations:
                print(f"  ⚠ No iterations found for PR #{pr_id}")
                return []
            
            # Get the latest iteration ID (last in the list)
            latest_iteration = iterations[-1]
            iteration_id = latest_iteration.get("id")
            
            # Fetch changes for the latest iteration compared to base (compareTo=0 means compare to base)
            skip = 0
            top = 100
            
            while True:
                changes_url = f"{self.base_url}/pullRequests/{pr_id}/iterations/{iteration_id}/changes"
                params = {
                    "api-version": "7.1",
                    "$top": top,
                    "$skip": skip,
                    "$compareTo": 0  # Compare to base (original state)
                }
                
                cr = self.session.get(changes_url, params=params)
                cr.raise_for_status()
                data = cr.json()
                
                change_entries = data.get("changeEntries", [])
                
                if not change_entries:
                    break
                
                for entry in change_entries:
                    item = entry.get("item", {})
                    
                    # Skip if no path
                    path = item.get("path")
                    if not path:
                        continue
                    
                    # Remove leading slash
                    if path.startswith("/"):
                        path = path[1:]
                    
                    files.add(path)
                
                # Check if there are more changes
                next_skip = data.get("nextSkip", 0)
                if next_skip == 0 or len(change_entries) < top:
                    break
                
                skip = next_skip
        
        except Exception as e:
            print(f"  ⚠ Error fetching iteration changes for PR #{pr_id}: {e}")
            return []
        
        return sorted(files)


class GitHubAnalyzer(PRAnalyzer):
    """GitHub specific implementation"""
    
    def __init__(self, token: str, owner: str, repo: str, ignore_paths: List[str]):
        self.owner = owner
        self.repo = repo
        self.base_url = f"https://api.github.com/repos/{owner}/{repo}"
        super().__init__(token, ignore_paths)
    
    def _build_session(self) -> requests.Session:
        s = requests.Session()
        s.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"
        })
        return s
    
    def get_all_prs(self, stop_at_pr: Optional[int] = None) -> List[Dict]:
        prs = []
        page = 1
        per_page = 100
        
        print("Fetching PRs from GitHub...")
        
        while True:
            params = {
                "state": "closed",
                "per_page": per_page,
                "page": page,
                "sort": "created",
                "direction": "desc"
            }
            
            url = f"{self.base_url}/pulls"
            r = self.session.get(url, params=params)
            r.raise_for_status()
            
            items = r.json()
            
            if not items:
                break
            
            # Add items, checking for stop condition
            for item in items:
                # Only include merged PRs
                if not item.get("merged_at"):
                    continue
                
                pr_id = item["number"]
                prs.append({
                    "id": pr_id,
                    "title": item["title"],
                    "raw": item
                })
                
                # Stop if we've reached the stop_at_pr
                if stop_at_pr and pr_id <= stop_at_pr:
                    print(f"Reached stop PR #{stop_at_pr}, stopping fetch")
                    return prs
            
            print(f"Fetched {len(prs)} PRs so far...")
            
            if len(items) < per_page:
                break
            
            page += 1
        
        return prs
    
    def get_changed_files(self, pr_id: int) -> List[str]:
        files = []
        page = 1
        per_page = 100
        
        while True:
            params = {
                "per_page": per_page,
                "page": page
            }
            
            url = f"{self.base_url}/pulls/{pr_id}/files"
            
            try:
                r = self.session.get(url, params=params)
                r.raise_for_status()
                items = r.json()
                
                if not items:
                    break
                
                for item in items:
                    filename = item.get("filename")
                    if filename:
                        files.append(filename)
                
                if len(items) < per_page:
                    break
                
                page += 1
            
            except Exception as e:
                print(f"  ⚠ Error fetching files for PR #{pr_id}: {e}")
                break
        
        return sorted(files)


def parse_categories(category_str: str) -> Dict[str, str]:
    """
    Parse category string in format: prefix1=CATEGORY1,prefix2=CATEGORY2
    Example: openedx/features/=FEATURES,lms/=LMS,cms/=CMS
    """
    if not category_str:
        return {}
    
    categories = {}
    for pair in category_str.split(","):
        pair = pair.strip()
        if "=" not in pair:
            continue
        prefix, category = pair.split("=", 1)
        categories[prefix.strip()] = category.strip()
    
    return categories


def write_detailed_csv(filename: str, rows: List[List]):
    """Write detailed CSV with one row per file"""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PR_ID", "PR_Title", "Category", "FilePath"])
        writer.writerows(rows)
    print(f"✔ Detailed CSV saved as {filename}")


def write_grouped_csv(filename: str, grouped: Dict[str, Dict]):
    """Write grouped CSV with one row per PR"""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PR_ID", "PR_Title", "FileCount", "Categories", "Files"])
        
        for pr_id, data in grouped.items():
            files_joined = "|".join(data["files"])
            categories_joined = "|".join(data["categories"])
            file_count = len(data["files"])
            
            writer.writerow([
                pr_id,
                data["title"],
                file_count,
                categories_joined,
                files_joined
            ])
    
    print(f"✔ Grouped CSV saved as {filename}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze PRs from Azure DevOps or GitHub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Azure DevOps
  python extract_github_azure_prs_with_categories.py azure --token YOUR_PAT --org ToastmastersInternational \\
    --project "PDE - edly LMS Integration" --repo edx-platform \\
    --ignore-paths "openedx/features/toastmasters_features/" \\
    --categories "openedx/features/=FEATURES,lms/=LMS,cms/=CMS"

  # GitHub with stop point
  python extract_github_azure_prs_with_categories.py github --token YOUR_TOKEN --owner openedx --repo edx-platform \\
    --ignore-paths "openedx/features/custom/" \\
    --categories "lms/=LMS,cms/=CMS" \\
    --stop-at-pr 5000

  # GitHub analyzing all PRs
  python extract_github_azure_prs_with_categories.py github --token YOUR_TOKEN --owner openedx --repo edx-platform \\
    --ignore-paths "openedx/features/custom/"
        """
    )
    
    subparsers = parser.add_subparsers(dest="platform", required=True, help="Platform to use")
    
    # Azure DevOps arguments
    azure_parser = subparsers.add_parser("azure", help="Azure DevOps")
    azure_parser.add_argument("--token", required=True, help="Personal Access Token")
    azure_parser.add_argument("--org", required=True, help="Organization name")
    azure_parser.add_argument("--project", required=True, help="Project name")
    azure_parser.add_argument("--repo", required=True, help="Repository name")
    azure_parser.add_argument(
        "--ignore-paths",
        required=True,
        help="Comma-separated list of paths to ignore (e.g., 'path1/,path2/')"
    )
    azure_parser.add_argument(
        "--categories",
        default="",
        help="Category mappings: prefix1=CAT1,prefix2=CAT2"
    )
    # GitHub arguments
    github_parser = subparsers.add_parser("github", help="GitHub")
    github_parser.add_argument("--token", required=True, help="Personal Access Token")
    github_parser.add_argument("--owner", required=True, help="Repository owner")
    github_parser.add_argument("--repo", required=True, help="Repository name")
    github_parser.add_argument(
        "--ignore-paths",
        required=True,
        help="Comma-separated list of paths to ignore (e.g., 'path1/,path2/')"
    )
    github_parser.add_argument(
        "--categories",
        default="",
        help="Category mappings: prefix1=CAT1,prefix2=CAT2"
    )
    
    # Common arguments for both platforms
    for subparser in [azure_parser, github_parser]:
        subparser.add_argument(
            "--stop-at-pr",
            type=int,
            help="Stop fetching when this PR ID/number is reached"
        )
        subparser.add_argument(
            "--output-detailed",
            default="core_prs_detailed.csv",
            help="Output filename for detailed CSV"
        )
        subparser.add_argument(
            "--output-grouped",
            default="core_prs_grouped.csv",
            help="Output filename for grouped CSV"
        )
    
    args = parser.parse_args()
    
    # Parse ignore paths and categories
    ignore_paths = [p.strip() for p in args.ignore_paths.split(",") if p.strip()]
    categories = parse_categories(args.categories)
    
    print(f"Platform: {args.platform.upper()}")
    print(f"Ignore paths: {ignore_paths}")
    print(f"Categories: {categories}")
    if args.stop_at_pr:
        print(f"Stop at PR: #{args.stop_at_pr}")
    print()
    
    # Create analyzer based on platform
    try:
        if args.platform == "azure":
            analyzer = AzureDevOpsAnalyzer(
                token=args.token,
                org=args.org,
                project=args.project,
                repo=args.repo,
                ignore_paths=ignore_paths
            )
        elif args.platform == "github":
            analyzer = GitHubAnalyzer(
                token=args.token,
                owner=args.owner,
                repo=args.repo,
                ignore_paths=ignore_paths
            )
        else:
            print(f"Unknown platform: {args.platform}")
            sys.exit(1)
        
        # Analyze PRs
        detailed_rows, grouped_data = analyzer.analyze_prs(categories, args.stop_at_pr)
        
        # Write outputs
        write_detailed_csv(args.output_detailed, detailed_rows)
        write_grouped_csv(args.output_grouped, grouped_data)
        
        # Summary
        unique_prs = len(grouped_data)
        total_files = len(detailed_rows)
        
        print(f"\n{'='*60}")
        print("✔ Analysis complete!")
        print(f"✔ Total PRs included: {unique_prs}")
        print(f"✔ Total changed files analyzed: {total_files}")
        print(f"{'='*60}")
    
    except requests.exceptions.RequestException as e:
        print(f"❌ API Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()