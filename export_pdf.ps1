$w = New-Object -ComObject Word.Application
$w.Visible = $false
$docPath = "C:\Users\User\Desktop\Project 2\bug_triage\VTU_MCA_Major_Project_Report_Bug_Triage.docx"
$pdfPath = "C:\Users\User\Desktop\Project 2\bug_triage\VTU_MCA_Major_Project_Report_Bug_Triage.pdf"

Write-Host "Opening Word Document..."
$d = $w.Documents.Open($docPath)

Write-Host "Updating Fields..."
$d.Fields.Update()

Write-Host "Saving as PDF..."
# 17 represents wdFormatPDF
$d.SaveAs([ref]$pdfPath, [ref]17)

$pages = $d.ComputeStatistics(2)
$words = $d.ComputeStatistics(0)

$d.Close(0)
$w.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($w) | Out-Null

Write-Host "PDF Generation Complete!"
Write-Host "PAGES in PDF: $pages"
Write-Host "WORDS: $words"
