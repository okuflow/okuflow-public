#Requires -Version 7.0
# Run on any release operator's computer with Git and an authenticated GitHub CLI.
# Use only the approval printed by publish_windows_release.ps1 -PrepareDraft.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-f]{64}$')][string]$ApprovalSha256
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'windows-installer/github_draft.ps1')
Confirm-OkuFlowGitHubDraft $Version $ApprovalSha256.ToLowerInvariant()
