# Render US Disc 1 field signage into a new replacement page on Windows.
# Unlike dialogue glyphs these letters are painted directly on the field.
param(
    [Parameter(Mandatory)][string]$Replacements,
    [Parameter(Mandatory)][string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
# bgroad_6, layer 4094, page 145, CLUT 15424. The four tiles at
# (0,-128)..(48,-128) are contiguous in this particular 3x page.
$page = 'psx-843b29657c7242e560ed78f246500e2c.png'
$source = (Resolve-Path -LiteralPath (Join-Path $Replacements $page)).Path
$dest = Join-Path ([IO.Directory]::CreateDirectory($OutputDirectory).FullName) $page
$bitmap = [Drawing.Bitmap]::new($source)
$resources = @($bitmap)
try {
    if ($bitmap.Width -ne 768 -or $bitmap.Height -ne 768) { throw 'Expected a 3x field page' }
    for ($y=537; $y -lt 573; $y++) {
        for ($x=213; $x -lt 354; $x++) {
            if ($bitmap.GetPixel($x,$y).A -ne 255) { throw 'Unexpected sign coverage' }
        }
    }
    $g = [Drawing.Graphics]::FromImage($bitmap)
    $resources += $g
    $g.SmoothingMode = [Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.SetClip([Drawing.Rectangle]::new(213,537,141,36))
    $panel = [Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(33,34,43))
    $stripe = [Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(181,165,218))
    $ink = [Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(236,236,227))
    $resources += @($panel,$stripe,$ink)
    $g.FillRectangle($panel,213,537,141,36)
    $edge = [Drawing.Drawing2D.GraphicsPath]::new()
    $resources += $edge
    $edge.AddLine(213,539,234,539)
    $edge.AddBezier(234,539,249,539,247,568,266,568)
    $edge.AddLine(266,568,354,568)
    $edge.AddLine(354,568,354,573)
    $edge.AddLine(354,573,213,573)
    $edge.CloseFigure()
    $g.FillPath($stripe,$edge)
    $g.FillEllipse($panel,219,543,23,23)
    $arrow = [Drawing.Pen]::new($ink,3)
    $resources += $arrow
    $g.DrawLine($arrow,230,548,230,562)
    $g.DrawLines($arrow,[Drawing.Point[]]@([Drawing.Point]::new(224,555),[Drawing.Point]::new(230,549),[Drawing.Point]::new(236,555)))
    $text = [Drawing.Drawing2D.GraphicsPath]::new()
    $font = [Drawing.FontFamily]::new('Segoe UI')
    $resources += @($text,$font)
    $text.AddString('Infirmary',$font,1,32,[Drawing.PointF]::Empty,[Drawing.StringFormat]::GenericTypographic)
    $b = $text.GetBounds()
    $sx = 93 / $b.Width
    $sy = 21 / $b.Height
    $map = [Drawing.Drawing2D.Matrix]::new($sx,0,0,$sy,(254-$sx*$b.X),(542-$sy*$b.Y))
    $resources += $map
    $text.Transform($map)
    $g.FillPath($ink,$text)
    $g.Flush()
    $stream = [IO.File]::Open($dest,[IO.FileMode]::CreateNew)
    try { $bitmap.Save($stream,[Drawing.Imaging.ImageFormat]::Png) } finally { $stream.Dispose() }
} finally {
    for ($i=$resources.Count-1; $i -ge 0; $i--) { $resources[$i].Dispose() }
}
