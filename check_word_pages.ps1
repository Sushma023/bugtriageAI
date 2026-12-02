$w = New-Object -ComObject Word.Application
$w.Visible = $false
$docPath = "C:\Users\User\Desktop\Project 2\bug_triage\VTU_MCA_Major_Project_Report_Bug_Triage.docx"
$d = $w.Documents.Open($docPath)
$pages = $d.ComputeStatistics(2)
$words = $d.ComputeStatistics(0)
$d.Close(0)
$w.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($w) | Out-Null
Write-Host "PAGES: $pages"
Write-Host "WORDS: $words"
