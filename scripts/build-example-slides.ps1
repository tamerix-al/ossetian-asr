$ErrorActionPreference = 'Stop'
$folder = Join-Path (Get-Location) 'results/e33_presentation'
$rows = Get-Content -Raw -Encoding UTF8 (Join-Path $folder 'examples.json') | ConvertFrom-Json
$app = New-Object -ComObject PowerPoint.Application
$deck = $app.Presentations.Add(0)
function Text($slide, $text, $top, $height, $size, $color=3355443) {
    $box = $slide.Shapes.AddTextbox(1,40,$top,880,$height)
    $box.TextFrame.TextRange.Text = $text
    $box.TextFrame.TextRange.Font.Name = 'Arial'
    $box.TextFrame.TextRange.Font.Size = $size
    $box.TextFrame.TextRange.Font.Color.RGB = $color
    return $box
}
try {
    $deck.PageSetup.SlideWidth = 960
    $deck.PageSetup.SlideHeight = 540
    $s = $deck.Slides.Add(1,12)
    $null = Text $s 'E3.3: распознавание с KenLM' 80 110 36
    $null = Text $s 'Примеры улучшений и ошибок' 220 70 28
    $null = Text $s '144 записи. Greedy WER: 35,51%; D3-clean: 11,84%. Задания для чтения ещё не сверены с аудио. Примеры выбраны по типу результата.' 350 140 21
    $i=0
    foreach($r in $rows) {
        $i++
        $s=$deck.Slides.Add($deck.Slides.Count+1,12)
        $title=if($i -le 3){'KenLM исправляет распознавание'}elseif($i -eq 6){'KenLM может ухудшить результат'}else{'Ошибки остаются после KenLM'}
        $null=Text $s $title 20 55 30
        $null=Text $s ('Задание: '+$r.reference) 90 100 22
        $g=$r.variants.'e3.3_greedy'
        $lm=$r.variants.'e3.3_d3_clean'
        $null=Text $s ('E3.3 Greedy — WER '+([math]::Round(100*$g.wer,1))+'%'+"`n"+$g.prediction) 200 110 21
        $null=Text $s ('E3.3 + KenLM — WER '+([math]::Round(100*$lm.wer,1))+'%'+"`n"+$lm.prediction) 325 110 21
        $audio=Join-Path $folder $r.audio
        $media=$s.Shapes.AddMediaObject2($audio,0,-1,40,460,55,45)
        $media.AnimationSettings.PlaySettings.PlayOnEntry=0
        $null=Text $s 'Нажмите значок для прослушивания. Эталон — непроверенное задание.' 465 50 16
    }
    $s=$deck.Slides.Add($deck.Slides.Count+1,12)
    $null=Text $s 'Ограничения оценки' 50 70 32
    $null=Text $s "KenLM заметно помогает на этих записях, но иногда меняет правильные слова и границы слов.`n`nТексты заданий не проверены по аудио. Пересечения с обучающими текстами LM не исключены.`n`nЭто иллюстрации; общие метрики рассчитаны по всем 144 записям. Полное сравнение с baseline сохранено в отчётах." 150 280 24
    $deck.SaveAs((Join-Path $folder 'E33_audio_examples.pptx'),24)
    $deck.Export((Join-Path $folder 'preview'),'PNG',1280,720)
} finally {
    $deck.Close()
    $app.Quit()
}
